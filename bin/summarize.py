#!/usr/bin/env python3

import argparse
import json
import os
import re
import sys
import threading

from utils import get_api_client, animate_spinner
from campaign_context import previous_summary, wiki_names
from quote_check import check_quotes
from transcript_text import cast_list, format_timestamp, load_registry, merge_turns, segment_times, speaker_labeler

# --- 🛠️ DATA PARSERS ---
def load_session_file(path):
    if not os.path.exists(path):
        print(f"❌ Error: Input session file '{path}' not found.")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def transcript_line(turn, label):
    """One transcript line for the LLM: H:MM:SS start, speaker label, text. The annotation scores
    are left out: on real sessions they barely tell lines apart, and they made the input about 60%
    longer."""
    start_time, _ = segment_times(turn)
    return f"[{format_timestamp(start_time)}] {label(turn.get('speaker'))}: {turn.get('text', '')}"

def continuity_context(names=None, previous=None):
    """Wiki names and the previous session's summary, for the top of a payload."""
    parts = []
    if names:
        parts.append("Names from the campaign wiki (the transcript may misspell them):\n" + ", ".join(names))
    if previous and previous[1]:
        parts.append(f"Previously, in session {previous[0]} (for continuity only; summarize only this session's transcript):\n{previous[1]}")
    return "".join(f"{part}\n\n" for part in parts)

def cast_context(registry):
    """Who plays whom, and how the transcript labels them, for the top of a payload."""
    cast = cast_list(registry)
    if not cast:
        return ""
    return (f"Players:\n{cast}\n\nTranscript lines are labelled \"Player (Character)\", or \"Player (DM)\" "
            "for the Dungeon Master. Refer to player characters by their character names, and to the "
            "Dungeon Master's lines by the NPC being voiced.\n\n")

def run_analysis_agent(session_data, session_metadata, client, model_name="qwen2.5", extra_instructions=None, registry=None,
                       names=None, previous=None):
    transcript = merge_turns(session_data["transcript"])
    registry = registry or {}
    label = speaker_labeler(session_data.get("speaker_identities") or {}, registry)
    players_info = cast_context(registry)
    names_info = continuity_context(names)
    continuity_info = continuity_context(names, previous)

    # We provide the FULL lexicon down to the LLM agent for plot alignment
    # (NPCs, Locations, Items, etc.) so it can accurately recognize lore!
    registry_info = json.dumps(session_data.get("campaign_metadata", {}).get("reference_lexicon", []), indent=2)

    # If an API URL is specified, we assume it's a large model capable of one-shotting the transcript
    is_remote = getattr(args, 'api_url', getattr(client, 'base_url', None) and "11434" not in str(getattr(client, 'base_url', '')))
    
    if is_remote:
        # --- PHASE 1/2: ONE-SHOT FULL TRANSCRIPT SUMMARY (REMOTE) ---
        print(f"\n🗺️  [Phase 1] Sending full transcript for one-shot synthesis...")
        transcript_text = "\n".join(transcript_line(seg, label) for seg in transcript)

        with open("prompts/chronicler.txt", "r", encoding="utf-8") as f:
            master_reduce_prompt_template = f.read()

        if extra_instructions:
            master_reduce_prompt_template += f"\n\nAdditional special instructions from the user to follow: {extra_instructions}"

        master_payload = f"Session Metadata:\n{json.dumps(session_metadata, indent=2)}\n\n{players_info}{continuity_info}Campaign Context:\n{registry_info}\n\nTranscript:\n{transcript_text}"

        stop_reduce = threading.Event()
        reduce_spinner = threading.Thread(target=animate_spinner, args=(stop_reduce, "Compiling and structuring master markdown matrix in one shot..."))
        reduce_spinner.start()

        final_response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": master_reduce_prompt_template},
                {"role": "user", "content": master_payload}
            ]
        )

        stop_reduce.set()
        reduce_spinner.join()
        print("✅ Full pipeline synthesis complete!")

        return final_response.choices[0].message.content

    # --- PHASE 1: LOSSLESS CHUNKING (MAP - LOCAL ONLY) ---
    print(f"\n🗺️  [Phase 1] Breaking long session into manageable chronological chapters...")
    # 900 seconds = 15-minute block increments
    chunk_duration = 900 
    chunks = []
    current_chunk = []
    chunk_start_time = segment_times(transcript[0])[0] if transcript else 0

    for seg in transcript:
        _, end_time = segment_times(seg)
        current_chunk.append(transcript_line(seg, label))

        if end_time - chunk_start_time >= chunk_duration:
            chunks.append("\n".join(current_chunk))
            current_chunk = []
            chunk_start_time = end_time
    if current_chunk:
        chunks.append("\n".join(current_chunk))

    print(f"📂 Fragmented session into {len(chunks)} chronological segments.")

    with open("prompts/archivist.txt", "r", encoding="utf-8") as f:
        archivist_prompt_template = f.read()

    if extra_instructions:
        archivist_prompt_template += f"\n\nAdditional special instructions from the user to follow: {extra_instructions}"

    partial_summaries = []
    
    for i, chunk_text in enumerate(chunks):
        chapter_num = i + 1
        print(f"   🎬 Processing Segment {chapter_num}/{len(chunks)}...")
        
        chunk_payload = f"{players_info}{names_info}Campaign Context:\n{registry_info}\n\nTranscript Section (Segment {chapter_num}):\n{chunk_text}\n"

        stop_chunk = threading.Event()
        chunk_spinner = threading.Thread(target=animate_spinner, args=(stop_chunk, f"Model processing segment {chapter_num}..."))
        chunk_spinner.start()

        chunk_response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": archivist_prompt_template},
                {"role": "user", "content": chunk_payload}
            ],
            temperature=0.1 # Low temperature for factual extraction
        )
        
        stop_chunk.set()
        chunk_spinner.join()
        
        partial_summaries.append(chunk_response.choices[0].message.content)
        print(f"   ✅ Segment {chapter_num} processed successfully.")

    # --- PHASE 2: MASTER FORMATTING (REDUCE) ---
    print(f"\n📉 [Phase 2] Formatting final master campaign log...")
    
    with open("prompts/chronicler.txt", "r", encoding="utf-8") as f:
        master_reduce_prompt_template = f.read()

    if extra_instructions:
        master_reduce_prompt_template += f"\n\nAdditional special instructions from the user to follow: {extra_instructions}"

    # Concatenate the lossless bullet points natively in Python
    master_text = "\n\n--- NEXT SEGMENT ---\n\n".join(partial_summaries)
    master_payload = f"Master Bullet Points:\n{master_text}"

    stop_reduce = threading.Event()
    reduce_spinner = threading.Thread(target=animate_spinner, args=(stop_reduce, "Compiling and structuring master markdown matrix..."))
    reduce_spinner.start()

    final_response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": master_reduce_prompt_template},
            {"role": "user", "content": f"Session Metadata:\n{json.dumps(session_metadata, indent=2)}\n\n{players_info}{continuity_info}".rstrip()},
            {"role": "user", "content": master_payload}
        ]
    )

    stop_reduce.set()
    reduce_spinner.join()
    print("✅ Full pipeline synthesis complete!")

    return final_response.choices[0].message.content

# --- 🎮 ARGUMENT PARSING INTERFACE ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map-Reduce Contextual Post-Session Analyzer (Local/Remote API).")
    parser.add_argument("campaign", help="Name of the campaign (e.g. 'netherdeep')")
    parser.add_argument("session", type=int, help="Session number (e.g. 1)")
    parser.add_argument("-m", "--model", default="qwen2.5", help="Target model name (default: qwen2.5).")
    parser.add_argument("-u", "--api-url", help="Optional remote API base URL (e.g. OpenAI, Anthropic via LiteLLM, Groq). If not specified, uses local inference.")
    parser.add_argument("-k", "--api-key", help="Optional API key for the remote endpoint.")
    parser.add_argument("--local", action="store_true", help="Force local inference usage and ignore defaults.json API URLs.")
    parser.add_argument("-i", "--instructions", help="Additional specific instructions for the agent (e.g. things to not miss).")
    
    from utils import apply_defaults
    apply_defaults(parser, 'summarize.py')
    args = parser.parse_args()
    
    if args.local:
        args.api_url = None
        args.api_key = None
    
    # Establish directory structures
    session_str = f"{str(args.session).zfill(3)}"
    target_dir = os.path.join("campaigns", args.campaign, "sessions", session_str)
    
    # Check for annotated first, fallback to standard transcript
    annotated_path = os.path.join(target_dir, "transcript_annotated.json")
    standard_path = os.path.join(target_dir, "transcript.json")
    metadata_path = os.path.join(target_dir, "session_info.json")
    
    if os.path.exists(annotated_path):
        input_path = annotated_path
    elif os.path.exists(standard_path):
        input_path = standard_path
    else:
        print(f"❌ Error: Found neither annotated nor core transcript in '{target_dir}'.")
        sys.exit(1)

    output_path = os.path.join(target_dir, "summary.md")
    
    # Check if a summary file already exists, and if so, safely archive it
    if os.path.exists(output_path):
        counter = 1
        while True:
            backup_path = os.path.join(target_dir, f"summary.{counter}.md")
            if not os.path.exists(backup_path):
                # We found a free backup name
                import shutil
                print(f"⚠️ Notice: Existing summary found. Backing up to: {backup_path}")
                shutil.move(output_path, backup_path)
                break
            counter += 1
        
    print(f"📥 Loading session artifact: {input_path}")
    data = load_session_file(input_path)
    metadata = load_session_file(metadata_path)
    
    client = get_api_client(api_url=args.api_url, api_key=args.api_key)
    
    registry = load_registry(args.campaign)
    previous = previous_summary(args.campaign, args.session)
    if previous[0] is not None:
        print(f"📜 Including the summary of session {previous[0]} for continuity.")
    markdown_report = run_analysis_agent(data, metadata, client, model_name=args.model, extra_instructions=args.instructions,
                                         registry=registry, names=wiki_names(args.campaign), previous=previous)

    # Check each quote against the transcript before timestamps become links
    markdown_report, quote_report = check_quotes(markdown_report, data["transcript"], data.get("speaker_identities") or {}, registry)
    counts = {status: sum(1 for entry in quote_report if entry["status"] == status)
              for status in ("ok", "retimed", "reattributed", "removed")}
    print(f"🔍 Quotes checked against the transcript: {counts['ok']} as written, {counts['retimed']} retimed, "
          f"{counts['reattributed']} reattributed, {counts['removed']} removed (not found).")
    for entry in quote_report:
        if entry["status"] != "ok":
            print(f"   {entry['status']}: \"{entry['quote'][:60]}\" ({entry['note']})")
    with open(os.path.join(target_dir, "quote_check.json"), "w", encoding="utf-8") as f:
        json.dump(quote_report, f, indent=2, ensure_ascii=False)

    media_url = metadata.get("media_url")
    if media_url:
        time_arg = metadata.get("media_url_timestamp_arg", "t")
        sep = "&" if "?" in media_url else "?"
        def _repl(m):
            open_bracket = m.group(1) or ""
            time_str = m.group(2)
            close_bracket = m.group(3) or ""
            parts = [int(x) for x in time_str.split(":")]
            seconds = sum(p * (60 ** i) for i, p in enumerate(reversed(parts)))
            link_text = f"{open_bracket}{time_str}{close_bracket}"
            return f"[{link_text}]({media_url}{sep}{time_arg}={seconds})"
        markdown_report = re.sub(r"([\[\(]?)(\d{1,2}(?::\d{2}){1,2})([\]\)]?)", _repl, markdown_report)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown_report)
        
    print(f"\n🎉 Process Complete! Final log written to: {output_path}")
