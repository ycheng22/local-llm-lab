#!/usr/bin/env bash
# kg.sh lib                       upload a new version of the lab2 library dataset (creates it the first time)
# kg.sh data                      same for kaggle_v2/data
# kg.sh push <slug> [timeout_s] [accelerator]
# kg.sh wait <slug>               poll until the run ends, print the final status
# kg.sh pull <slug>               download outputs to a new timestamped folder (never overwrites)
# kg.sh whoami                    print the account the CLI is using
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
K="$ROOT/.venv/Scripts/kaggle"
# Notebooks and datasets go to $U: set KAGGLE_USER to your Kaggle username.
# The CLI prefers ~/.kaggle/access_token over KAGGLE_CONFIG_DIR, so the token is passed explicitly.
export KAGGLE_CONFIG_DIR="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}"
[ -f "$KAGGLE_CONFIG_DIR/access_token" ] && export KAGGLE_API_TOKEN="$(tr -d '
' < "$KAGGLE_CONFIG_DIR/access_token")"
U="${KAGGLE_USER:?set KAGGLE_USER to your Kaggle username}"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
dataset() {     # uploads a staged copy whose metadata id names $U; the source folder (frozen data included) is never edited
  local src="$ROOT/kaggle_v2/$1" id="$U/$2" st; st="$(mktemp -d)"
  cp -r "$src/." "$st/"; find "$st" -name __pycache__ -type d -prune -exec rm -rf {} +
  python -c "import json,sys;p=sys.argv[1]+'/dataset-metadata.json';m=json.load(open(p));m['id']=sys.argv[2];json.dump(m,open(p,'w'),indent=1)" "$st" "$id"
  if "$K" datasets status "$id" >/dev/null 2>&1; then "$K" datasets version -p "$(cygpath -w "$st")" -m "update" --dir-mode zip
  else "$K" datasets create -p "$(cygpath -w "$st")" --dir-mode zip; fi
  rm -rf "$st"
}
case "$1" in
  lib) dataset lib llm-lab-v2-utils ;;
  data) dataset data llm-lab-v2-data ;;
  sets) dataset train_sets llm-lab-v2-train-sets ;;
  adapters) dataset adapters llm-lab-v2-adapters ;;
  whoami) "$K" config view | sed -n 's/^- username: //p' ;;
  push) a=(); [ -n "${3:-}" ] && a+=(-t "$3"); [ -n "${4:-}" ] && a+=(--accelerator "$4")
        st="$(mktemp -d)"; cp -r "$ROOT/kaggle_v2/kernels/$2/." "$st/"; sed -i "s#\"KAGGLE_USER/#\"$U/#" "$st/kernel-metadata.json"     # staged copy, placeholder filled in
        "$K" kernels push -p "$(cygpath -w "$st")" "${a[@]}"; rm -rf "$st" ;;
  wait) while :; do s=$("$K" kernels status "$U/$2" 2>&1); case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$s"; break;; esac; sleep 30; done ;;
  pull) o="$ROOT/kaggle_v2/outputs/$2_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$o"
        "$K" kernels output "$U/$2" -p "$(cygpath -w "$o")" ${3:+--file-pattern "$3"}; echo "$o" ;;
esac
