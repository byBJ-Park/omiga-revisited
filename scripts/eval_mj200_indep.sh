#!/usr/bin/env bash
# Independent evaluation episodes (environment seeds 60000-60099) for the OMIGA+BC and BC actors: the eta of each dataset is
# selected on the episodes of scripts/eval_mj200.sh (seeds 50000-50099) and reported on these. CPU only, PAR jobs at a time.
#   results/omiga_bc_eval_mj200_base60000.jsonl   checkpoints/omiga_bc/eta*
#   results/bc_eval_mj200_base60000.jsonl         checkpoints/bc
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES= BASE=${BASE:-60000}
{
  for d in checkpoints/omiga_bc/eta*/TD3BC-*-s[0-9]; do [ -f $d/actor_final.pt ] || continue
    e=$(basename $(dirname $d)); e=${e#eta}; n=$(basename $d); c=${n#TD3BC-}; c=${c%-s*}; s=${n##*-s}
    echo "results/omiga_bc_eval_mj200_base$BASE.jsonl $c det:$d/actor_final.pt::$c-eta$e-s$s"; done
  for d in checkpoints/bc/B-*-s[0-9]; do [ -f $d/actor_final.pt ] || continue
    n=$(basename $d); c=${n#B-}; c=${c%-s*}; echo "results/bc_eval_mj200_base$BASE.jsonl $c det:$d/actor_final.pt::$n"; done
} | xargs -P $PAR -L 1 bash -c '$PY_EVAL -m omiga_rev.eval_mj200 --base $BASE --out $0 --cell $1 "$2"'
$PY_EVAL - <<'EOF'
import json, os, re
B = os.environ["BASE"]
for name, pat in (("bc", r"B-(?P<cell>.+)-s(?P<seed>\d)$"), ("omiga_bc", r"(?P<cell>.+)-eta(?P<eta>[\d.]+)-s(?P<seed>\d)$")):
    path = f"results/{name}_eval_mj200_base{B}.jsonl"; rows = [json.loads(l) for l in open(path)]
    for r in rows:
        m = re.match(pat, r["run"]).groupdict(); r["seed"] = int(m["seed"])
        if "eta" in m: r["eta"] = float(m["eta"])
    open(path, "w").write("".join(json.dumps(r) + "\n" for r in rows))
EOF
echo "INDEP-EVAL-DONE $(date)" >> logs/eval_indep.log
