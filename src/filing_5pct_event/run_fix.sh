#!/bin/bash
# 생존편향 고친 0~4단계 재실행 (GW_FIX=1 → results_fix/, charts_fix/)
cd "$(dirname "$0")"
export GW_FIX=1
for s in step0_check.py step1_base.py step2_rev1.py step3_rev2.py step4_rev3.py; do
  echo "=== $s $(date '+%H:%M:%S')"
  python "$s" || { echo "실패 $s"; exit 1; }
done
echo "=== 전체 끝 $(date '+%H:%M:%S')"
