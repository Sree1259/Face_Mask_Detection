#!/usr/bin/env bash
# One command: download data, train, and run the demos.
set -e
export TF_CPP_MIN_LOG_LEVEL=2
python scripts/download_face_detector.py
python scripts/download_dataset.py
python -m src.train --epochs "${EPOCHS:-20}"
python scripts/make_demo_media.py
python -m src.detect_image --image examples/demo_group.jpg
python -m src.detect_video --video examples/demo_clip.mp4
echo
echo "Done. Results are in output/. Start the web app with:"
echo "  streamlit run app/streamlit_app.py"
