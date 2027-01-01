#!/bin/zsh
# Text-to-motion in a live MuJoCo window (macOS needs mjpython for the viewer).
# mjpython must find the shared libpython of the venv's base interpreter (mise install):
cd "$(dirname "$0")"
export DYLD_LIBRARY_PATH="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
exec .venv/bin/mjpython -m g1.text2motion "$@"
