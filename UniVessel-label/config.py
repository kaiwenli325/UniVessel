import os

ROOT_DIR = os.path.dirname(__file__)

# REANIMATE (1D flow estimation) directories.
# Flow estimation is not required for vessel-mask / bifurcation generation and
# is disabled in this release, but the paths are kept for completeness.
REANIMATE_DIR = os.path.join(ROOT_DIR, "Reanimate/Reanimate")
REANIMATE_TMP_DIR_LOC = os.path.join(ROOT_DIR, "temp")

# RetinaGen (C#/.NET procedural vessel simulation) directories.
#
# RETINAGEN_DIR must point at the compiled RetinaGen build output, i.e. the
# directory containing the RetinaGen executable (e.g. the .NET
# ``bin/Release/net6.0`` folder). RETINAGEN_DATA_DIR is a working directory
# RetinaGen uses for intermediate data.
#
# Set them through environment variables, or edit the fallbacks below:
#   export RETINAGEN_DIR=/path/to/RetinaGen/bin/Release/net6.0
#   export RETINAGEN_DATA_DIR=/path/to/retinagen_data
RETINAGEN_DIR = os.environ.get(
    "RETINAGEN_DIR",
    os.path.join(ROOT_DIR, "RetinaGen", "RetinaGen", "bin", "Release", "net6.0"),
)
RETINAGEN_DATA_DIR = os.environ.get(
    "RETINAGEN_DATA_DIR",
    os.path.join(ROOT_DIR, "retinagen_data"),
)
