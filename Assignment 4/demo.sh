#!/usr/bin/env bash
# Live demonstration for the instructor (USB cable).  Graded data in logs/trials is never touched:
# demo runs go to logs/demo/.
#   ./demo.sh          check -> one live run -> plot
#   ./demo.sh again    another live run -> plot (skips the check)
cd "$(dirname "$0")"
source ~/rm_setup.sh >/dev/null 2>&1
B='\033[1;36m'; N='\033[0m'
echo -e "${B}Waiting for the robot on USB (192.168.42.2) ...${N}"
until ping -c 1 -W 1 192.168.42.2 >/dev/null 2>&1; do sleep 2; printf '.'; done; echo " connected."
if [ "$1" != "again" ]; then
  echo -e "${B}STEP 1  Check (robot does not move): the bearing must match the layout within about 0.5 deg${N}"
  python -u run_trials.py check
  read -r -p "Bearing OK? ENTER = run the demo, Ctrl-C = stop and move the tag " _
fi
echo -e "${B}STEP 2  Live run: EKF (odometry + bearing to the tag) and odometry alone, side by side${N}"
python -u run_trials.py demo
echo -e "${B}STEP 3  Plot of this run${N}"
python scripts/demo_plot.py
echo -e "${B}Graded results: report/report.pdf  (xdg-open report/report.pdf)${N}"
