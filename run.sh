#!/bin/bash
cd "$(dirname "$0")"
export OPENCV_IO_ENABLE_OPENEXR=0
source venv/bin/activate
streamlit run dashboard/app.py --server.headless true
