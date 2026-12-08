#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time

print("🔄 Diarize Script initializing...")

from utils import get_api_client
from transcript_text import is_resolved, merge_speaker_names, speaker_labeler

def load_campaign_registry(campaign_dir):
    registry_path = os.path.join(campaign_dir, "campaign_registry.json")
    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️ Notice: 'campaign_registry.json' not found in {campaign_dir}. Running with clean defaults.")
    return {"campaign_name": "Unknown Campaign", "entities": []}

def run_diarization(campaign_name, session_num, force_overwrite=False, api_url=None, api_key=None, model_name="qwen2.5"):
    diarization_start_time = time.time()
    
    campaign_dir = os.path.join("campaigns", campaign_name)
    session_str = f"{str(session_num).zfill(3)}"
    target_dir = os.path.join(campaign_dir, "sessions", session_str)
    
    if not os.path.exists(target_dir):
        print(f"❌ Error: Session directory '{target_dir}' does not exist.")
        sys.exit(1)
        
    output_json_path = os.path.join(target_dir, "transcript.json")
    
    if not os.path.exists(output_json_path):
         print(f"❌ Error: Cannot run Diarization Scribe. No existing 'transcript.json' at {output_json_path}")
         sys.exit(1)
         
    with open(output_json_path, "r", encoding="utf-8") as f:
         manifest = json.load(f)
         processed_transcript = manifest.get("transcript", [])

    REGISTRY = load_campaign_registry(campaign_dir)

    # Keep what voice biometrics (match_speakers.py) or manual tagging already resolved, and only
    # ask the Scribe about the rest.
    identities = dict(manifest.get("speaker_identities") or {})
    speakers = sorted({str(seg.get("speaker")) for seg in processed_transcript if str(seg.get("speaker", "")).startswith("SPEAKER_")})
    unmapped = [tag for tag in speakers if not is_resolved(tag, identities.get(tag))]
    if not unmapped:
        print("✅ Every speaker is already identified; the Scribe has nothing to resolve.")
        return
    print(f"🔎 Already identified: {len(speakers) - len(unmapped)} of {len(speakers)} speakers. Asking the Scribe about {', '.join(unmapped)}.")
    label = speaker_labeler(identities, REGISTRY)

    print("\n🧠 [Agent: Scribe] Connecting for Identity Resolution Phase...")
    client = get_api_client(api_url=api_url, api_key=api_key)

    snippet_lines = []

    total_lines = len(processed_transcript)
    if total_lines > 150:
        chunk_size = 50
        indices = list(range(0, chunk_size)) + \
                  list(range(total_lines // 2 - chunk_size // 2, total_lines // 2 + chunk_size // 2)) + \
                  list(range(total_lines - chunk_size, total_lines))
        indices = sorted(list(set(i for i in indices if 0 <= i < total_lines)))
        sample_segments = [processed_transcript[i] for i in indices]
    else:
        sample_segments = processed_transcript

    for seg in sample_segments:
        snippet_lines.append(f"{label(seg.get('speaker'))}: {seg.get('text', '')}")
    transcript_snippet = "\n".join(snippet_lines)[:10000]

    # The players are who the tags map to; the NPC list only invites mapping a tag to a character
    # the Dungeon Master voices.
    players = [{key: player[key] for key in ("player_name", "type", "character_full_name", "character_short_name")
                if player.get(key)} for player in REGISTRY.get("players", [])]
    registry_info = json.dumps(players, indent=2)
    known = "\n".join(f"- {tag} is {identities[tag]}" for tag in speakers if tag not in unmapped)

    try:
        with open("prompts/scribe.txt", "r", encoding="utf-8") as f:
            identity_prompt_template = f.read()
    except FileNotFoundError:
         print("⚠️ Warning: 'prompts/scribe.txt' missing. Skipping AI Diarization alignment.")
         identity_prompt_template = None
         
    if identity_prompt_template:
        json_example = "{\n  \"" + unmapped[0] + "\": \"Player Name\",\n  \"...\": \"...\"\n}"
        known_info = f"Speakers already identified (their lines are labelled with their names):\n{known}\n\n" if known else ""
        identity_payload = (f"Campaign Registry players:\n{registry_info}\n\n{known_info}Transcript Snippet:\n{transcript_snippet}\n\n"
                            f"REQUIREMENTS:\n1. Map each of these speaker tags to a player_name from the registry: {', '.join(unmapped)}.\n"
                            f"2. If you don't know who is speaking, use \"Unknown\".\n3. ONLY RETURN THIS EXACT JSON FORMAT:\n{json_example}")

        print("Scribe aligning actor identities...")
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": identity_prompt_template},
                    {"role": "user", "content": identity_payload}
                ],
                
            )
            
            raw_json = response.choices[0].message.content
            # print(f"[Debug] raw AI identity output:\n{raw_json}")
            
            import re
            json_match = re.search(r'\{[\s\S]*\}', raw_json)
            if json_match:
                clean_json = json_match.group(0)
            else:
                clean_json = raw_json.strip()

            loaded_json = json.loads(clean_json)
            
            valid_map = {}
            for key, val in loaded_json.items():
                if str(key).startswith("SPEAKER_"):
                     if isinstance(val, dict):
                         val = str(val.get('name', list(val.values())[0] if val else 'Unknown'))
                     elif isinstance(val, list):
                         val = str(val[0]) if val else 'Unknown'
                     valid_map[key] = str(val)
                     
            identities, filled = merge_speaker_names(identities, valid_map, REGISTRY)
            print(f"👥 AI Resolved Speakers:\n{json.dumps({tag: identities[tag] for tag in filled}, indent=4)}")
            still_unknown = [tag for tag in unmapped if tag not in filled]
            if still_unknown:
                print(f"   Still unidentified: {', '.join(still_unknown)}")

        except Exception as e:
            print(f"⚠️ Warning: AI Identity mapping failed. Keeping the identities found so far. Details: {e}")

    print(f"✅ Diarization and Identity Resolution complete. ({time.time() - diarization_start_time:.2f}s)")

    # Update the identities in place: the rest of the manifest (players, session number, audio path)
    # is still needed downstream.
    manifest["speaker_identities"] = identities
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)

    print(f"🎉 Success! Identity mapping updated in: {output_json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Linux Optimized DnD Identity Mapper.")
    parser.add_argument("campaign", help="Name of the campaign (e.g. 'netherdeep')")
    parser.add_argument("session", type=int, help="Session number (e.g. 1)")
    parser.add_argument("-f", "--force", action="store_true", help="Force overwrite if the session directory already exists.")
    parser.add_argument("-u", "--api-url", default=None, help="Optional OpenAI-compatible API endpoint (e.g., https://api.openai.com/v1)")
    parser.add_argument("-k", "--api-key", default=None, help="API Key for remote endpoint. Overrides local secrets.json")
    parser.add_argument("-m", "--model", default="qwen2.5", help="Model to use for summarization. Default: qwen2.5. Good remote choice: gpt-4o")
    parser.add_argument("--local", action="store_true", help="Force local inference usage and ignore defaults.json API URLs.")
    from utils import apply_defaults
    apply_defaults(parser, 'diarize.py')
    args = parser.parse_args()
    
    if args.local:
        args.api_url = None
        args.api_key = None
    
    run_diarization(args.campaign, args.session, force_overwrite=args.force, api_url=args.api_url, api_key=args.api_key, model_name=args.model)
