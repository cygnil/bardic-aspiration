# RPG Post-Session Pipeline

A set of tools for processing and analyzing session audio for tabletop role-playing games. It uses WhisperX for speech-to-text alignment and PyAnnote for speaker diarization.

## Prerequisites

You will need `ffmpeg` installed on your system.
To install `ffmpeg` on Ubuntu/Debian/WSL:
```bash
sudo apt update && sudo apt install -y ffmpeg
```
For Windows Native, install `ffmpeg` via winget or Scoop and ensure it's in your PATH.

You will also need Python 3.

## Installation and Setup

Select the installation script based on your operating system:

### Linux / macOS / WSL
Run the included `setup.sh` bash script:
```bash
bash setup.sh
```

### Windows Native
Run the included PowerShell script (requires PowerShell execution policies to allow local scripts, typically `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`):
```powershell
.\setup.ps1
```

Both scripts will automatically:
1. Check for `ffmpeg` availability.
2. Create a clean Python virtual environment named `dnd_env`.
3. Install PyTorch with CUDA GPU acceleration components.
4. Install WhisperX and other required dependencies (such as `pydub`, `openai`, `transformers`).
5. Generate template files for `secrets.json` and `campaign_registry.json` if they do not already exist.

## Configuration

After running `setup.sh`, you need to configure a few things before running the pipeline:

1. **`secrets.json`**: Update this file with your Hugging Face token, which is required for PyAnnote. Any API tokens may also be added here based on the API URL, although you can also specify them on the command line.
  ```json
  {
    "HF_TOKEN": "PASTE_YOUR_HUGGINGFACE_TOKEN_HERE",
    "API_KEYS": {
      "api.openai.com": "sk-123456..."
    }
  }
  ```

2. **Create a Campaign**: Run the initialization script to scaffold a new campaign directory (which will hold transcripts, summaries, and recaps).
  ```bash
  source dnd_env/bin/activate
  python create_campaign.py "Homebrouhaha"
  ```
  This creates `campaigns/Homebrouhaha/` containing a default registry and folders for its sessions.

3. **`defaults.json`**: Optional configuration JSON stored securely in the root repository. Defines base default variable mappings applied dynamically against specific tools. Use this to permanently set configuration properties like `--model` or `--api-url` globally instead of manually passing arguments to the CLI every time. 

  Supported arguments vary by script, but commonly include `--model`, `--api-url`, and `--api-key`. CLI arguments provided at runtime will override these defaults. `run_pipeline.py` passes its own `--model`, `--api-url` and `--api-key` only to steps (`diarize.py`, `summarize.py`, `update_wiki.py`, `recap.py`) that have no entry for them here, unless you type them on its command line, which overrides every step. The wizard always uses each step's own entry, so give `diarize.py` one too, or it runs on the local model. Example structure:
  ```json
  {
      "run_pipeline.py": {
          "--model": "llama3.1:70b"
      },
      "diarize.py": {
          "--model": "llama3.1:70b"
      },
      "recap.py": {
          "--model": "gpt-4o-mini",
          "--api-url": "https://api.openai.com/v1"
      }
  }
  ```

4. **`campaign_registry.json`**: Populate the newly created `campaigns/Homebrouhaha/campaign_registry.json` file with your party's lore names and keywords used in the campaign.
  ```json
  {
    "campaign_name": "Homebrouhaha",
    "players": [
      {
        "player_name": "Gary",
        "type": "Dungeon Master"
      },
      {
        "player_name": "Stu",
        "type": "Player Character",
        "character_full_name": "Disco Steve",
        "character_short_name": "Steve",
        "ipa_pronunciations": ["ˈdɪskoʊ stiːv"],
        "keywords": ["Stevie"]
      }
    ],
    "entities": [
      {
        "character_full_name": "Daisy the Mortician",
        "character_short_name": "Daisy",
        "type": "NPC",
        "factions": ["The Bear Brigade"],
        "ipa_pronunciations": ["ˈdeɪ.zi ðə mɔːrˈtɪʃən"],
        "keywords": [],
        "common_misspellings": {
            "Daisy": ["Dazey", "Desey"]
        }
      },
      {
        "name": "Spira",
        "type": "Location",
        "ipa_pronunciations": ["ˈspaɪrə", "ˈspɪərə"],
        "keywords": ["The Haunted Land"]
      }
    ]
  }
  ```

You may optionally include a `common_misspellings` tag for players or entities to instruct the transcribe logic to forcefully swap phonetic transcriptions that whisper hallucinates into the correct lore name prior to writing the output transcript! This should be formatted as a dictionary where the key is the target correct lore word, and the value is an array of strings representing the mistaken spellings.

## Usage

Ensure your virtual environment is active:
```bash
source dnd_env/bin/activate
```

There are two primary ways to run processing: Interactive Mode (Recommended) or Automated CLI.

### Interactive Wizard (Recommended)
If you prefer a guided step-by-step terminal UI that lets you manually assign speakers by physically listening to isolated soundbites, use the interactive pipeline:

```bash
python bin/wizard_pipeline.py
```
This wizard will prompt you for the YouTube link/file path, ask for titles/dates, process extraction, dynamically stream the audio samples to your desktop, and let you type in names leveraging an autocomplete widget built precisely from your `campaign_registry.json`.

### Automated CLI Pipeline (Advanced)
If you prefer a totally headless "Point, Execute, Forget" workflow compatible with scheduled CRON tasks and batch scripts, you can execute the primary wrapper directly:
```bash
python bin/run_pipeline.py /path/to/session.mp3 my_campaign 1 -l 90 --model qwen2.5
```
- `<input>`: Path to the raw session audio file, remote URL (e.g. YouTube), or tracks folder
- `<campaign>`: Name of the campaign (e.g., `netherdeep`)
- `<session>`: Session number (e.g., `1`)
- `-l`, `--length`: Target audio recap length in seconds (optional, default: 90)
- `-m`, `--model`: Target local or remote model engine (optional, default: qwen2.5)
- `-u`, `--api-url`: API URL for remote inference (optional)
- `-k`, `--api-key`: API Key for remote inference (optional)
- `-n`, `--next`: Peek at next session's summary to target foreshadowing (optional)
- `--skip`: List of step numbers to skip (1-10) (optional, e.g. `--skip 1 3`)
- `--info`: Optional raw JSON string of extra session metadata to inject (optional)
- `-t`, `--match-threshold`: Match confidence threshold for biometric matching (optional, default: 0.55)
- `--max-speakers`: Most speakers in the recording, DM and guests included (optional, default: the number of players in the campaign registry)

### Pipeline Steps (For `--skip`)

The pipeline consists of the following 10 steps. You can pass these numbers to the `--skip` argument to bypass specific stages (e.g., `--skip 1 2 3`):

1. **WhisperX Audio Transcription** (`transcribe.py`): Speech-to-text transcription with alignment. Whisper is primed with the players' and characters' names, then names from the campaign wiki (from the latest sessions first) and the registry, as many as fit in its prompt. Diarization looks for at most as many speakers as the registry has players (pass `--max-speakers` when guests join), lines are split where the speaker changes mid-line, and each speaker's average voice is saved to `speaker_embeddings.json`.
2. **Speaker Reference Sample Extraction** (`extract_samples.py`): Writes about 30 s of each speaker to `samples/<speaker>.mp3`, for listening: clean 2-8 s lines with no one else speaking.
3. **Pre-Diarization Voice Biometric Mapping** (`match_speakers.py`): Compares each speaker's voice with the recordings in `campaigns/<campaign>/reference_audio/` (one file per player, named after them) and with voices saved from confirmed sessions. A speaker is only named when the best voice is close enough (`-t`, default 0.55) and clearly ahead of the next (`--margin`, default 0.1). See [Voice matching](#voice-matching).
4. **Scribe Identity Resolution** (`diarize.py`): Speaker diarization and identity mapping.
5. **Laughter and Highlights** (`annotate.py`): Scores the laughter after each line with MIT's AudioSet classifier (per-second scores go to `reactions.json`), then has an LLM read the transcript 2.5 minutes at a time and pick out highlights, each with a kind (funny, dramatic, surprising or roleplay), a 1-10 score and a reason, and what kind of scene each stretch is. Both go into `transcript_annotated.json`. It uses the pipeline's model settings like the other LLM steps; `--skip-llm` scores laughter only.
6. **Visual Summary Generation** (`visualize.py`): Graphs laughter with the highlights marked, the pace of talk across the session's scenes (both averaged over 60 s), and speaking time per player.
7. **LLM Context Mapping & Session Summary Synthesis** (`summarize.py`): AI-driven summary of the session, written from the transcript with speakers named, the campaign wiki's names and the previous session's summary. Each quote is then checked against the transcript: wrong timestamps and speakers are corrected, quotes that can't be found are removed, and `quote_check.json` in the session folder records what changed.
8. **Librarian Automated Entity Tracking** (`update_wiki.py`): Updates the campaign wiki with new entities.
9. **Wiki Markdown Retroactive Entity Linker** (`relink_wiki.py`): Cross-references and links entities across wiki markdowns.
10. **Pydub Cinematic Audio Recap Splicing** (`recap.py`): Cuts the audio recap from the highlights and the summary's quotes. The LLM ranks the candidate clips (the summary's quotes and up to 60 of the best highlights); clips are then taken in rank order, kept apart so they come from all through the session, until the target length (`-l`) is reached, and played in time order. Each clip keeps its whole moment, setup included, with 200 ms of padding either side and a little more when the table laughs.

### Transcription Memory and Recovery

Transcription defaults to batch size 1 and `int8_float16` on supported GPUs
(otherwise a supported precision is selected). Whisper and alignment models are
loaded separately. Audio is decoded in five-minute windows with two seconds of
context on either side; word timestamps determine window ownership to reduce
boundary duplication. Checkpoints are saved after transcription and alignment
under the session's `.transcription_checkpoints` directory.

```bash
python bin/transcribe.py recording.mp3 netherdeep 12
python bin/transcribe.py recording.mp3 netherdeep 12 --resume
```

GPU out-of-memory errors reduce the transcription batch size, then fall back to
CPU if batch size 1 still fails. Alignment and single-file speaker diarization
also retry on CPU. CPU processing can be substantially slower. Diarization still
loads the full recording into system RAM to preserve session-wide speaker identities.

Optional transcription controls: `--batch-size 4`, `--compute-type float16`,
`--model medium`, `--window-seconds 120`, `--device cpu`, and `--max-speakers 6` or
`--min-speakers 4` for diarization. These flags apply to
direct invocations of the transcription script. `--resume` reuses compatible
checkpoints, including across device or precision changes; changing the source
file, model, noise threshold, campaign hotwords, or window size starts fresh work.
Without `--resume`, checkpoints are regenerated; `--force` permits replacing an
existing session. Final transcript output remains unchanged in structure.

### Voice matching

`match_speakers.py` names a session's speakers by voice. It compares each speaker's
average voice (from `speaker_embeddings.json`, or for sessions transcribed before it
existed, from their cleanest 2-8 s lines) with each player's known voice: their
recording in `reference_audio/`, averaged with the voices saved from sessions you
have confirmed.

Confirming sessions makes matching more reliable, since those voices come from your
own table's microphone. Once a session's `speaker_identities` are right (the wizard
asks after you name speakers by ear), save its voices with:

```bash
python bin/match_speakers.py netherdeep 14 --confirm
```

This writes them to `reference_audio/voices.json`; confirming a session again replaces
its voices. `--dry-run` prints the matches and scores without saving them.

Run the focused regression checks with `python -m unittest discover -s tests -v`
in the project environment (requires NumPy and FFmpeg, but no models or GPU).

## Web Hosting

The generated files and campaign wiki are designed to be easily hosted as a static website. The root `www/` directory contains the core HTML, CSS, and JS components to display and navigate your campaigns.

To host your generated campaigns online:
1. Upload the entire `www/` directory to the root of your web server or static hosting provider (like GitHub Pages, Vercel, or an Apache/Nginx server).
2. Publish each campaign into a `campaigns/` folder beside it (resulting in `www/campaigns/<campaign>/`), using `bin/publish.py` as described below.
3. The web app uses client-side JavaScript to discover and load the JSON manifests from `www/campaigns/`, allowing it to serve as a fully self-contained wiki, transcription viewer, and audio player without requiring a backend database.

Avoid copying a campaign folder to the server wholesale: it also contains the raw session audio (`source_audio.mp3`, often hundreds of MB per session), speaker samples, your players' reference voice recordings, and pipeline bookkeeping, none of which the viewer needs.

### Publishing Updates

`bin/publish.py` uploads only the files the viewer reads (session summaries, transcripts, graphs, recaps, and the wiki), and only those that are new or modified. Because the wiki relinker also edits older session summaries, it checks the whole campaign rather than just the latest session.

Add the server details to `secrets.json` under `PUBLISH`. Entries are keyed by campaign name; a `default` entry fills in anything a campaign leaves out, and `{campaign}` in `remote_dir` is replaced with the campaign name:
```json
{
  "PUBLISH": {
    "default": {
      "host": "example.com",
      "user": "my_shell_user",
      "identity_file": "~/.ssh/bardic_publish",
      "remote_dir": "/home/my_shell_user/example.com/campaigns/{campaign}"
    },
    "netherdeep": {
      "method": "scp"
    }
  }
}
```
- `host`, `remote_dir`: required. `remote_dir` is the campaign's own folder on the server; its parent folder must already exist.
- `user`, `port`, `identity_file`: optional. `host` may also be an alias from `~/.ssh/config`.
- `method`: `rsync` (default) or `scp`.

Store the path to an SSH key rather than a password. Without a key, you will be prompted for the password when the script connects. To create a key and install it on the server:
```bash
ssh-keygen -t ed25519 -f ~/.ssh/bardic_publish
ssh-copy-id -i ~/.ssh/bardic_publish.pub my_shell_user@example.com
```

Then publish:
```bash
python bin/publish.py netherdeep --dry-run   # list what would change
python bin/publish.py netherdeep
```
- `--method scp`: use scp when the server doesn't allow rsync (overrides the config).
- `--delete`: also remove server files that no longer exist locally, such as wiki entries undone by `revert_wiki.py`. Files outside the published set, including `.htaccess`, are never removed.
- `--full` (scp only): upload every file again.

rsync compares against the server directly. scp can't, so the script keeps a record of what it uploaded in the campaign's `.publish_state.json`. If you change files on the server by hand, run with `--full` once. On DreamHost, rsync needs a user with shell access, which you can turn on for the user in the DreamHost panel. For an SFTP-only user, try `--method scp`: OpenSSH 9.0 and later send scp over SFTP.

To publish automatically after each pipeline run, use the plugin hook shown under [Extensibility and Plugins](#extensibility-and-plugins).

## Extensibility and Plugins

The pipeline supports a **plugin hook system** that allows you to run custom scripts at various stages of the processing pipeline. This enables seamless integration of additional functionality (like publishing to your web server) without modifying the core codebase.

### How Plugins Work

Plugins are defined in the `plugins.json` file in the root directory. It contains arrays of shell commands associated with pipeline lifecycle hooks. Each hook fires at a specific stage, and commands execute sequentially. `run_pipeline.py` will automatically substitute variables into your commands:

- `{campaign}`: Campaign name
- `{session}`: Session number

### Available Hooks

| Hook | Fires After |
|------|------------|
| `post_transcribe` | Transcription completes |
| `post_extract_samples` | Sample extraction finishes |
| `post_diarize` | Speaker diarization completes |
| `post_annotate` | Annotation processing finishes |
| `post_visualize` | Visualization generation completes |
| `post_summarize` | Session summary generation finishes |
| `post_update_wiki` | Wiki updates complete |
| `post_relink_wiki` | Wiki relinking finishes |
| `post_recap` | Recap generation completes |
| `pipeline_complete` | Entire pipeline finishes successfully |

### Example: Publish After Each Run

To upload the new session and wiki changes to your web server as soon as the pipeline finishes (see [Publishing Updates](#publishing-updates)), define it in your `plugins.json`:

```json
{
  "pipeline_complete": [
    "python bin/publish.py {campaign}"
  ]
}
```

The orchestrator will replace the wildcard arguments and run it as an external sub-process. Because it uses standard shell execution under the hood, your plugins can be written in Node.js, bash, Go, or any language you prefer.
