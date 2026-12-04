#!/usr/bin/env bash
# Phase 5 robot session: wait for the robot, run every step in order, record the terminal output.
# Usage:  ./go.sh        (USB cable, default - keeps the laptop's internet)      ./go.sh wifi   (robot Wi-Fi)
# Finished steps are kept: run it again after a problem and answer "n" to the steps already done.
cd "$(dirname "$0")"
source ~/rm_setup.sh >/dev/null 2>&1
if [ "$1" = "wifi" ]; then CONN=ap; IP=192.168.2.1; else CONN=rndis; IP=192.168.42.2; fi
mkdir -p logs/session
echo "Waiting for the robot at $IP ($CONN) ... (Ctrl+C to quit)"
until ping -c 1 -W 1 "$IP" >/dev/null 2>&1; do sleep 2; printf '.'; done
echo; echo "Robot found."; sleep 3
LOG="logs/session/session_$(date +%Y%m%d_%H%M%S).txt"
script -q -e -c "python -u run5.py session --conn $CONN" "$LOG"
echo; echo "Terminal log saved to $LOG"
echo "Tell Claude Code: session done"
