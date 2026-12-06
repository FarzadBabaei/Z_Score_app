#!/bin/bash
python -m streamlit run zscore.py --server.port ${PORT:-8501} --server.address 0.0.0.0
