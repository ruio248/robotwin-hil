"""Pure H-step windows from verified physical-step traces.

Only an original query transition may retain a partial, archived final chunk.
New overlapping windows require H physically executed actions and, unless
terminal, H physically executed bootstrap actions starting exactly at t+H.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    next_start: int | None
    original: bool
    partial: bool
    done: bool


def make_windows(length: int, stride: int, horizon: int = 10) -> list[Window]:
    if length <= 0 or horizon <= 0 or stride <= 0:
        raise ValueError('length, horizon and stride must be positive')
    if horizon % stride:
        raise ValueError('stride must divide the original query horizon')
    rows = []
    for start in range(0, length, horizon):
        end = min(start + horizon, length)
        rows.append(Window(start, end, None if end == length else end,
                           True, end - start < horizon, end == length))
    for start in range(0, length - horizon + 1, stride):
        if start % horizon == 0:
            continue
        end = start + horizon
        if end != length and start + 2 * horizon > length:
            continue
        rows.append(Window(start, end, None if end == length else end,
                           False, False, end == length))
    return sorted(rows, key=lambda row: row.start)


def return_for_start(start: int, length: int, horizon: int,
                     d_score: np.ndarray, gamma: float = .9) -> float:
    if not 0 <= start < length or len(d_score) != length + 1:
        raise ValueError('invalid start or score trace')
    total = 0.
    weight = 1.
    step = start
    while step < length:
        step = min(step + horizon, length)
        total += weight * float(d_score[step])
        weight *= gamma
    return total


def materialize_window(trace: dict, window: Window, horizon: int = 10) -> dict:
    length = int(trace['length'])
    if not 0 <= window.start < window.end <= length:
        raise ValueError('window outside episode')
    feature = np.asarray(trace['features'])
    state = np.asarray(trace['state'])
    score = np.asarray(trace['d_score'])
    physical = np.asarray(trace['physical_actions'])
    query = np.asarray(trace['query_actions'])
    if len(feature) != length + 1 or len(state) != length + 1 or len(score) != length + 1:
        raise ValueError('missing physical-step observation')
    if len(physical) != length or len(query) != (length + horizon - 1) // horizon:
        raise ValueError('missing executed action')
    if window.original:
        action = query[window.start // horizon]
        if not np.array_equal(action[:window.end-window.start],
                              physical[window.start:window.end]):
            raise ValueError('archived query chunk differs from executed actions')
    else:
        if window.end - window.start != horizon:
            raise ValueError('new sliding window has partial action chunk')
        action = physical[window.start:window.end]
    next_action = None
    if not window.done:
        if window.next_start != window.end:
            raise ValueError('bootstrap must begin at t+H')
        if window.original:
            next_action = query[window.next_start // horizon]
        else:
            next_action = physical[window.next_start:window.next_start+horizon]
            if len(next_action) != horizon:
                raise ValueError('missing full bootstrap action')
    limit = int(trace['limit'])
    return dict(feature=feature[window.start], state=state[window.start],
                action=action, time=1-window.start/limit,
                reward=float(score[window.end]),
                next_feature=feature[window.end], next_state=state[window.end],
                next_action=next_action, next_time=1-window.end/limit,
                done=window.done, original=window.original,
                partial=window.partial,
                phase=window.start % horizon, start=window.start, end=window.end,
                mc_return=return_for_start(window.start, length, horizon, score))
