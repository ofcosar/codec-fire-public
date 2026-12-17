"""FLAME 2: turn the verified frame map into labelled video clips.

Input (all written by notebooks/02_flame2_label_check.ipynb or shipped with the dataset):
  * manifests/flame2_frame_map_rgb.csv   one row per 254p frame: video, frame_254p, video_frame, shift, err, method
  * manifests/flame2_alignment_rgb.json  per block (= video): the crop of the video that the 254p frames show
  * raw/flame2/.../#10) Frame Pair Labels.txt   label ranges over 254p frames ("a b FS", F/S = Y/N)
  * manifests/flame2_manifest.csv        the source videos (rel_path, size, fps, frames)

Output: manifests/flame2_clips_manifest.csv, one row per clip. A clip is a run of 254p frames that
  * come from the same video,
  * have the same label,
  * map to consecutive video frames (a gap of missing video frames ends the clip),
  * does not contain a frame with two labels (frame 41,642 is listed twice in the labels file; it is left out).

Nothing is copied: each row names the source video, the first and last video frame (0-based, inclusive,
counted like select=eq(n) in notebook 02) and the crop. codecfire.encode.normalise cuts the clip
frame-exactly when it is encoded. The rules and the reasons for them are in docs/flame2_clips.md.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

CLASS_NAMES = {'YY': 'fire_smoke', 'YN': 'fire_nosmoke', 'NN': 'nofire_nosmoke', 'NY': 'nofire_smoke'}

CLIP_FIELDS = [
    'dataset', 'clip_id', 'rel_path', 'label', 'fire', 'smoke', 'class_name', 'subset', 'video',
    'src_dataset', 'src_rel_path', 'start_frame', 'end_frame', 'frames', 'start_s', 'end_s', 'duration_s',
    'frame_254p_start', 'frame_254p_end', 'label_range', 'run', 'piece',
    'crop_x', 'crop_y', 'crop_w', 'crop_h', 'src_width', 'src_height', 'fps',
    'uncertain_rows', 'per_frame_rows', 'label_source', 'error',
]


def read_frame_map(path) -> list[dict]:
    """Rows of flame2_frame_map_rgb.csv as dicts with int fields, sorted by 254p frame."""
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append({'video': int(r['video']), 'frame_254p': int(r['frame_254p']),
                         'video_frame': int(r['video_frame']), 'method': r.get('method', '')})
    rows.sort(key=lambda r: r['frame_254p'])
    seen = Counter(r['frame_254p'] for r in rows)
    dup = [k for k, n in seen.items() if n > 1]
    if dup:
        raise ValueError(f'frame map lists 254p frames more than once: {dup[:10]}')
    return rows


def read_labels(path) -> tuple[list[tuple[int, int, str]], dict[int, str], set[int]]:
    """Ranges of the FLAME 2 labels file, the label of every frame, and frames given two different labels."""
    ranges = []
    for line in open(path):
        m = re.match(r'\s*(\d+)\s+(\d+)\s+([YN]{2})\s*$', line)
        if m:
            ranges.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    if not ranges:
        raise ValueError(f'no label ranges found in {path}')
    label, conflict = {}, set()
    for a, b, lab in ranges:
        for i in range(a, b + 1):
            if i in label and label[i] != lab:
                conflict.add(i)
            label.setdefault(i, lab)
    return ranges, label, conflict


def read_crops(alignment_json) -> dict[int, tuple[int, int, int, int]]:
    j = json.load(open(alignment_json))
    return {int(k): tuple(int(v) for v in blk['crop']) for k, blk in j.items() if 'crop' in blk}


def find_runs(fmap: list[dict], label: dict[int, str], exclude: set[int] = frozenset()) -> list[list[dict]]:
    """Split the frame map into runs (same video, same label, consecutive 254p and video frames)."""
    runs, cur = [], []
    for r in fmap:
        f = r['frame_254p']
        if f in exclude or f not in label:
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur:
            p = cur[-1]
            same = (r['video'] == p['video'] and label[f] == label[p['frame_254p']]
                    and f == p['frame_254p'] + 1 and r['video_frame'] == p['video_frame'] + 1)
            if r['video'] == p['video'] and r['video_frame'] <= p['video_frame']:
                raise ValueError(f'frame map goes backwards in video {r["video"]} at 254p frame {f} '
                                 f'({p["video_frame"]} -> {r["video_frame"]})')
            if not same:
                runs.append(cur)
                cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    return runs


def split_run(n: int, piece_frames: int | None, min_frames: int) -> list[tuple[int, int]]:
    """(offset, length) pieces of a run of n frames. Pieces have piece_frames frames; a remainder shorter
    than min_frames is dropped. piece_frames None: one piece, the whole run."""
    if not piece_frames or n <= piece_frames:
        return [(0, n)] if n >= min_frames else []
    out = [(o, min(piece_frames, n - o)) for o in range(0, n, piece_frames)]
    return [(o, k) for o, k in out if k >= min_frames]


def _range_of(f, ranges):
    for a, b, lab in ranges:
        if a <= f <= b:
            return f'{a}-{b}'
    return ''


def build_clips(fmap, ranges, label, conflict, crops: dict | None, videos: dict[int, dict],
                min_frames: int = 30, piece_frames: int | None = None, use_crop: bool = True,
                dataset: str = 'flame2_clips', src_dataset: str = 'flame2') -> tuple[list[dict], dict]:
    """Clip rows for the manifest, and a summary of what was left out.

    videos: {k: row of flame2_manifest.csv for '#k) RGB Video k'} (rel_path, width, height, fps, frames).
    """
    runs = find_runs(fmap, label, exclude=conflict)
    clips, dropped = [], []
    for ri, run in enumerate(runs, 1):
        k = run[0]['video']
        v = videos[k]
        fps = Fraction(str(v['fps'])).limit_denominator(1001) if '/' not in str(v['fps']) else Fraction(v['fps'])
        if abs(float(fps) - 29.97) < 0.01:
            fps = Fraction(30000, 1001)
        lab = label[run[0]['frame_254p']]
        pieces = split_run(len(run), piece_frames, min_frames)
        if not pieces:
            dropped.append({'run': ri, 'video': k, 'label': lab, 'frames': len(run),
                            'frame_254p_start': run[0]['frame_254p'], 'reason': f'shorter than {min_frames} frames'})
        for pi, (o, n) in enumerate(pieces, 1):
            part = run[o:o + n]
            a, b = part[0]['video_frame'], part[-1]['video_frame']
            assert b - a + 1 == n
            if b >= int(v['frames']):
                raise ValueError(f'video {k} has {v["frames"]} frames but the map uses frame {b}')
            name = f'v{k}_{a:05d}-{b:05d}_{lab}'
            crop = crops.get(k) if (use_crop and crops) else None
            methods = Counter(r['method'] for r in part)
            clips.append({
                'dataset': dataset, 'clip_id': name, 'rel_path': f'rgb/{name}', 'label': lab,
                'fire': lab[0], 'smoke': lab[1], 'class_name': CLASS_NAMES[lab], 'subset': 'rgb', 'video': k,
                'src_dataset': src_dataset, 'src_rel_path': v['rel_path'], 'start_frame': a, 'end_frame': b,
                'frames': n, 'start_s': round(float(a / fps), 3), 'end_s': round(float((b + 1) / fps), 3),
                'duration_s': round(float(n / fps), 3),
                'frame_254p_start': part[0]['frame_254p'], 'frame_254p_end': part[-1]['frame_254p'],
                'label_range': _range_of(part[0]['frame_254p'], ranges), 'run': ri, 'piece': pi,
                'crop_x': crop[0] if crop else '', 'crop_y': crop[1] if crop else '',
                'crop_w': crop[2] if crop else '', 'crop_h': crop[3] if crop else '',
                'src_width': v['width'], 'src_height': v['height'], 'fps': f'{fps.numerator}/{fps.denominator}',
                'uncertain_rows': methods.get('uncertain', 0), 'per_frame_rows': methods.get('per-frame', 0),
                'label_source': 'labels file via frame map', 'error': '',
            })
        if pieces and sum(n for _, n in pieces) < len(run):
            dropped.append({'run': ri, 'video': k, 'label': lab, 'frames': len(run) - sum(n for _, n in pieces),
                            'frame_254p_start': run[0]['frame_254p'], 'reason': 'remainder after splitting'})
    in_clips = sum(c['frames'] for c in clips)
    labelled = sum(1 for r in fmap if r['frame_254p'] in label)
    summary = {
        'runs': len(runs), 'clips': len(clips), 'frames_in_clips': in_clips,
        'frames_in_map': len(fmap), 'frames_excluded_two_labels': sorted(conflict),
        'frames_dropped': labelled - len(conflict & {r['frame_254p'] for r in fmap}) - in_clips,
        'dropped': dropped,
        'by_label': {lab: {'clips': sum(c['label'] == lab for c in clips),
                           'frames': sum(c['frames'] for c in clips if c['label'] == lab)}
                     for lab in sorted({c['label'] for c in clips})},
    }
    return clips, summary


def preburn_clips(manifest_rows, crop_1080p: tuple[int, int, int, int] | None, piece_frames: int | None = None,
                  min_frames: int = 30, dataset: str = 'flame2_clips', src_dataset: str = 'flame2') -> list[dict]:
    """Optional negatives: the two pre-burn videos (#17, #18), cut with the same crop as the labelled 1080p clips.
    They are not in the labels file; 'no fire, no smoke' comes from them being filmed before ignition."""
    out = []
    for r in manifest_rows:
        if r.get('subset') != 'rgb_preburn' or r.get('error'):
            continue
        n_all = int(r['frames'])
        fps = Fraction(30000, 1001) if abs(float(r['fps']) - 29.97) < 0.01 else Fraction(str(r['fps']))
        crop = crop_1080p if (crop_1080p and int(r['width']) == 1920 and int(r['height']) == 1080) else None
        m = re.search(r'Video (\d+)', r['rel_path'])
        tag = f'preburn{m.group(1) if m else r["clip_id"]}'
        for pi, (a, n) in enumerate(split_run(n_all, piece_frames, min_frames), 1):
            b = a + n - 1
            name = f'{tag}_{a:05d}-{b:05d}_NN'
            out.append({
                'dataset': dataset, 'clip_id': name, 'rel_path': f'rgb_preburn/{name}', 'label': 'NN', 'fire': 'N',
                'smoke': 'N', 'class_name': CLASS_NAMES['NN'], 'subset': 'rgb_preburn', 'video': tag,
                'src_dataset': src_dataset, 'src_rel_path': r['rel_path'], 'start_frame': a, 'end_frame': b,
                'frames': n, 'start_s': round(float(a / fps), 3), 'end_s': round(float((b + 1) / fps), 3),
                'duration_s': round(float(n / fps), 3), 'frame_254p_start': '', 'frame_254p_end': '', 'label_range': '',
                'run': '', 'piece': pi,
                'crop_x': crop[0] if crop else '', 'crop_y': crop[1] if crop else '',
                'crop_w': crop[2] if crop else '', 'crop_h': crop[3] if crop else '',
                'src_width': r['width'], 'src_height': r['height'], 'fps': f'{fps.numerator}/{fps.denominator}',
                'uncertain_rows': '', 'per_frame_rows': '', 'label_source': 'pre-burn video (filmed before ignition)',
                'error': '',
            })
    return out


def rgb_videos(manifest_rows) -> dict[int, dict]:
    out = {}
    for r in manifest_rows:
        m = re.match(r'#(\d)\) RGB Video', Path(r['rel_path']).name)
        if m and r.get('subset') == 'rgb':
            out[int(m.group(1))] = r
    return out


def write_manifest(path, clips):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.part')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CLIP_FIELDS)
        w.writeheader()
        w.writerows(clips)
    tmp.replace(path)


def make_manifest(data_root, labels_file=None, out=None, min_frames: int = 30, piece_frames: int | None = None,
                  use_crop: bool = True, include_preburn: bool = True, log=print) -> tuple[list[dict], dict]:
    """Read the inputs under data_root (codec-fire-data/), write manifests/flame2_clips_manifest.csv."""
    root = Path(data_root)
    man = root / 'manifests'
    if labels_file is None:
        labels_file = next((root / 'raw' / 'flame2').rglob('*Frame Pair Labels*.txt'))
    with open(man / 'flame2_manifest.csv', newline='') as f:
        mrows = list(csv.DictReader(f))
    fmap = read_frame_map(man / 'flame2_frame_map_rgb.csv')
    ranges, label, conflict = read_labels(labels_file)
    crops = read_crops(man / 'flame2_alignment_rgb.json')
    clips, summary = build_clips(fmap, ranges, label, conflict, crops, rgb_videos(mrows), min_frames=min_frames,
                                 piece_frames=piece_frames, use_crop=use_crop)
    if include_preburn:
        c1080 = next((crops[k] for k in sorted(crops) if crops[k][3] == 1080), None) if use_crop else None
        pb = preburn_clips(mrows, c1080, piece_frames=piece_frames, min_frames=min_frames)
        summary['preburn_clips'] = len(pb)
        clips += pb
    write_manifest(out or man / 'flame2_clips_manifest.csv', clips)
    log(f"{summary['clips']} labelled clips from {summary['runs']} runs, {summary['frames_in_clips']} of "
        f"{summary['frames_in_map']} mapped frames; left out: frames {summary['frames_excluded_two_labels']} "
        f"(two labels), {summary['frames_dropped']} others")
    return clips, summary
