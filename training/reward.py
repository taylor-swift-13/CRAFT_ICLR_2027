"""verl batch reward callback. Preserve original order even after batch balancing."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from urllib.request import Request, urlopen


def _score(group):
    program, answers = group
    url = os.environ.get("CRAFT_REWARD_URL", "http://127.0.0.1:8000").rstrip("/")
    payload = {"program": program, "rollouts": [{"code": answer} for answer in answers]}
    request = Request(url + "/reward", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        result = json.load(response)
    scores = result["rollout_rewards"]
    if ("houdini" not in result["filter_mode"] or len(scores) != len(answers)
            or not all(math.isfinite(value) for value in scores)):
        raise ValueError("Incomplete or uncertified reward group")
    return scores


def compute_score(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    size = len(solution_strs)
    if not size or not all(len(field) == size for field in (data_sources, ground_truths, extra_infos)):
        raise ValueError("Invalid batch dimensions")
    groups = defaultdict(list)
    for i, (source, truth, info) in enumerate(zip(data_sources, ground_truths, extra_infos)):
        groups[(source, info["file_id"], truth["raw_code"])].append(i)
    if any(len(ids) != 8 for ids in groups.values()):
        raise ValueError("GRPO requires exactly eight responses for each distinct prompt")
    work = [(program, [solution_strs[i] for i in ids])
            for (_, _, program), ids in groups.items()]
    scores = [None] * size
    with ThreadPoolExecutor(max_workers=int(os.getenv("CRAFT_REWARD_WORKERS", "4"))) as pool:
        for ids, values in zip(groups.values(), pool.map(_score, work)):
            for i, value in zip(ids, values):
                scores[i] = value
    return scores
