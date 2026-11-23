"""Replay the published English personal-answer benchmark through the local IELTS tutor in Chrome."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import wave


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / 'data' / 'ielts_english_first_pass_chrome.json'


def pcm_hash(path):
    with wave.open(str(path)) as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f'Expected 16 kHz mono PCM16: {path}')
        return sha256(reader.readframes(reader.getnframes())).hexdigest()


def ami_pcm_range(url, first, last):
    request = Request(url, headers={'Range': f'bytes={first}-{last}'})
    for attempt in range(6):
        try:
            with urlopen(request, timeout=40) as response:
                header = response.headers.get('Content-Range', '')
                if response.status != 206 or not header.startswith(f'bytes {first}-{last}/'):
                    raise ValueError('The AMI server did not honor the requested time interval')
                audio = response.read(last - first + 2)
                if len(audio) != last - first + 1:
                    raise ValueError('Incomplete AMI recording')
                return audio
        except HTTPError as error:
            if error.code not in (502, 503, 504) or attempt == 5:
                raise
            # One of the university mirror's routes can remain unavailable to
            # urllib while the system HTTP client reaches the same exact URL.
            if attempt == 0 and shutil.which('curl'):
                size = last - first + 1
                result = subprocess.run([
                    'curl', '--fail', '--silent', '--show-error', '--location',
                    '--max-time', '45', '--max-filesize', str(size), '--range', f'{first}-{last}',
                    '--write-out', '%{http_code}', url,
                ], capture_output=True)
                if (result.returncode == 0 and len(result.stdout) == size + 3
                        and result.stdout.endswith(b'206')):
                    # get_recording verifies every returned sample against the published PCM hash.
                    return result.stdout[:-3]
            time.sleep(min(2 ** attempt, 5))


def get_recording(row, directory, download):
    target = directory / (row['key'] + '.wav')
    if target.exists() and pcm_hash(target) == row['pcm_sha256']:
        return target
    if not download:
        raise ValueError(f'Missing original recording or checksum mismatch: {target}. Use --download to fetch it.')
    with TemporaryDirectory(dir=directory) as temp:
        wav = Path(temp) / 'original.wav'
        if row['source'] == 'AMI':
            first, last = row['byte_range']
            raw = ami_pcm_range(row['audio_url'], first, last)
            with wave.open(str(wav), 'wb') as writer:
                writer.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                writer.writeframes(raw)
        elif row['source'] == 'Tatoeba':
            mp3 = Path(temp) / 'original.mp3'
            with urlopen(row['single_reader_static_url'], timeout=40) as response:
                payload = response.read(2_000_001)
            if sha256(payload).hexdigest() != row['source_sha256']:
                raise ValueError(f"The original Tatoeba recording changed: {row['audio_id']}")
            mp3.write_bytes(payload)
            subprocess.run(['mpg123', '-q', '-m', '-r', '16000', '--no-gapless', '-w', str(wav), str(mp3)], check=True)
        elif row['source'] == 'CORAAL':
            mp3 = Path(temp) / 'interview.mp3'
            with urlopen(row['audio_url'], timeout=120) as response, mp3.open('wb') as output:
                shutil.copyfileobj(response, output)
            if sha256(mp3.read_bytes()).hexdigest() != row['source_sha256']:
                raise ValueError(f"The original CORAAL interview changed: {row['key']}")
            ffmpeg = shutil.which('ffmpeg')
            if not ffmpeg:
                from imageio_ffmpeg import get_ffmpeg_exe
                ffmpeg = get_ffmpeg_exe()
            duration = round(row['end_seconds'] - row['start_seconds'], 4)
            subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                            '-ss', str(row['start_seconds']), '-i', str(mp3), '-t', str(duration),
                            '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav)], check=True)
        elif row['source'] in ('ASCEND', 'SpeechOcean762'):
            if row['source'] == 'ASCEND':
                query = urlencode({'dataset': 'CAiRE/ASCEND', 'config': 'main',
                                   'split': row['split'], 'offset': row['row_index'], 'length': 1})
                with urlopen('https://datasets-server.huggingface.co/rows?' + query, timeout=40) as response:
                    record = json.load(response)['rows'][0]['row']
                if Path(record['path']).name != row['source_name']:
                    raise ValueError(f"ASCEND index no longer identifies {row['source_name']}")
                url = record['audio'][0]['src']
            else:
                url = row['audio_url']
            with urlopen(url, timeout=40) as response:
                original = response.read(2_000_001)
            if sha256(original).hexdigest() != row['source_sha256']:
                raise ValueError(f"Original recording changed: {row['key']}")
            wav.write_bytes(original)
        else:
            raise ValueError(f"Unknown source: {row['source']}")
        if pcm_hash(wav) != row['pcm_sha256']:
            raise ValueError(f"Audio identity check failed for {row['key']}")
        wav.replace(target)
    return target


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*|\d+", text.lower().replace('’', "'"))


def spoken_words(text):
    # Keep wrong-language words as recognition errors in the bilingual tutor.
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold().replace('’', "'"))


def word_edit_distance(expected, actual):
    previous = list(range(len(actual) + 1))
    for i, ref_word in enumerate(expected, 1):
        current = [i]
        for j, heard in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref_word != heard)))
        previous = current
    return previous[-1]


def replay(row, args):
    key = row['key']
    tokenize = spoken_words if 'useful_partial' in row.get('after', {}) else words
    if not re.fullmatch(r'[A-Za-z0-9._-]+', key):
        raise ValueError('Invalid recording identifier')
    source = get_recording(row, args.audio_dir, args.download)
    log = args.results_dir / (key + '.json')
    env = dict(os.environ, SAM_IELTS_SETUP=json.dumps(row['before']['setup']))
    cmd = ['node', str(ROOT / 'scripts/evaluate_ru_chrome.cjs'), str(source), args.url, str(log)]
    completed = subprocess.run(cmd, env=env, timeout=180)
    # Exit 2 means Chrome never opened a microphone. A submitted recording is never retried.
    if completed.returncode == 2:
        completed = subprocess.run(cmd, env=env, timeout=180)
    if completed.returncode and not (completed.returncode == 1 and log.is_file()):
        completed.check_returncode()
    audit = json.loads(log.read_text())
    if not audit.get('streams') or len(audit['listens']) > 1 or len(audit['replies']) > 1:
        raise ValueError(f'The snapshot does not isolate one microphone turn for {key}. See {log}')
    if not audit['listens']:
        count = len(tokenize(row['reference']))
        return row['source'], Counter({'technical_no_asr_result': 1, 'recordings': 1,
                                       'reference_words': count, 'word_edits': count})
    recognition = audit['listens'][0]
    if audit['replies']:
        turn = audit['replies'][0]
        partial = bool(turn.get('partialExcerpt') or recognition.get('partialExcerpt'))
        if partial:
            decision = 'partial_follow_up_for_review'
        else:
            exact = tokenize(turn['heard']) == tokenize(row['reference'])
            decision = 'exact_first_pass' if exact else 'wrong_first_pass'
        if 'useful_partial' in row.get('after', {}):
            review_reply = 'judgement' in row['after']
            decision = 'partial_follow_up_for_review' if partial else (
                'full_exact' if not review_reply and tokenize(turn['heard']) == tokenize(row['reference'])
                else 'full_submission_for_review')
            for prior in (row['after'], row['before']):
                if (turn['heard'] == prior['sent'] and
                        (prior['decision'] in ('grounded_partial_follow_up', 'wrong_partial_follow_up')) == partial
                        and (not (partial or review_reply) or turn['reply'] == prior['teacher_reply'])):
                    decision = prior['decision']
                    break
    else:
        parts = [v for v in audit.get('voice', []) if v.get('afterListen', bool(v.get('waveform')))]
        cue = ' '.join(v['text'] for v in parts).casefold()
        if not cue:
            cue = (audit.get('voice') or [{}])[-1].get('text', '').casefold()
        confirming = (audit['ui']['phase'] == 'Жду подтверждения'
                      or 'yes or no' in cue or cue.startswith('i heard:') or 'did you say' in cue)
        decision = 'confirmation' if confirming else 'repeat_or_review'
    reference = tokenize(row['reference'])
    hypothesis = tokenize(recognition.get('text', ''))
    counts = Counter({decision: 1, 'recordings': 1, 'reference_words': len(reference),
                      'word_edits': word_edit_distance(reference, hypothesis),
                      'exact_awaiting_confirmation': int(decision == 'confirmation' and reference == hypothesis)})
    reply_audio = [v for v in audit.get('voice', []) if v.get('afterListen', bool(v.get('waveform')))]
    if audit.get('playback') and reply_audio:
        counts['completed_audible_response'] = int(
            len(audit['playback']) == len(reply_audio)
            and all(p.get('started') and p.get('ended') for p in audit['playback'])
            and all(v.get('waveform', {}).get('rms', 0) > .001 for v in reply_audio))
    return row['source'], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio_dir', type=Path, help='Directory containing the original WAV recordings')
    parser.add_argument('results_dir', type=Path, help='Fresh directory for the raw Chrome snapshots')
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    parser.add_argument('--url', default='http://127.0.0.1:8765/#ielts')
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--download', action='store_true', help='Fetch the licensed original audio and verify each checksum')
    args = parser.parse_args()
    rows = json.loads(args.report.read_text())['recordings']
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if any((args.results_dir / (r['key'] + '.json')).exists() for r in rows):
        parser.error('Choose a results directory without an earlier snapshot for this benchmark')
    totals = {source: Counter() for source in sorted({r['source'] for r in rows})}
    totals['all'] = Counter()
    with ThreadPoolExecutor(args.jobs) as executor:
        for source, counts in executor.map(lambda row: replay(row, args), rows):
            totals[source].update(counts)
            totals['all'].update(counts)
    for counts in totals.values():
        if counts['reference_words']:
            counts['wer'] = round(counts['word_edits'] / counts['reference_words'], 4)
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
