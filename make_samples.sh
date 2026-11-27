#!/bin/bash
# Make three sample voice notes with macOS text-to-speech (`say`) and convert them to WAV.
# The last one is 44.1 kHz stereo on purpose, to show that voice_notes.py resamples it.
set -euo pipefail
cd "$(dirname "$0")/samples"
say -o standup.aiff "Quick update for the data team stand-up. Yesterday I finished cleaning the sales dataset and removed about two thousand duplicate rows. Today I will build the monthly revenue chart in seaborn and send it to Priya before lunch. One blocker: I still need read access to the marketing database, so I will ask Arjun for that this afternoon."
say -o reminder.aiff "Note to self. Remember to submit the internship application on Friday. Before that, update my resume with the pandas pull requests and ask Professor Mehta for a recommendation letter."
say -o idea.aiff "Idea for a side project. A small app that listens to lecture recordings and writes short study notes with key terms, so I can revise faster before exams."
afconvert -f WAVE -d LEI16@16000 -c 1 standup.aiff standup.wav
afconvert -f WAVE -d LEI16@16000 -c 1 reminder.aiff reminder.wav
afconvert -f WAVE -d LEI16@44100 -c 2 idea.aiff idea_44k_stereo.wav
rm -f ./*.aiff
ls -1 ./*.wav
