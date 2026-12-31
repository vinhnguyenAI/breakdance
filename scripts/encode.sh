#!/bin/bash
cd "$(dirname "$0")/.."; mkdir -p output
ffmpeg -y -loglevel error -framerate 30 -i build/final/%04d.png -vf "noise=alls=3:allf=t,format=yuv420p" -c:v libx264 -preset slow -crf 17 -movflags +faststart output/airflares_1080p.mp4
