"""Input data and run outputs are independent of the source tree and caller's cwd."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
# Only redirects these three stages. Upstream data, camera calibrations and assets stay read-only.
RESULTS = Path(os.environ.get("LOWALT3D_RESULTS") or OUTPUTS).expanduser().resolve()
SINGLE_BUILDING = RESULTS / "DJI_01_AutoStage1"
CAMPUS = RESULTS / "DJI_01_Campus"
BUILDING_CLUSTER = RESULTS / "DJI_01_Campus_Structured"
CAMPUS_WORK = CAMPUS / "work"
STAGES = {
    "single_building": SINGLE_BUILDING,
    "campus": CAMPUS,
    "building_cluster": BUILDING_CLUSTER,
}
SURVEY = OUTPUTS / "DJI_01_openmvs_20261209"
PGSR = OUTPUTS / "DJI_01_pgsr_geoprior_20261207"
COLMAP = ROOT / "data" / "DJI_01_recon_20261201"
PHOTOS = ROOT / "data" / "DJI_01"
FUSED = ROOT / "data" / "DJI_01_openmvs_20261209" / "fused.ply"
OCR_PACKAGES = OUTPUTS / "DJI_01_AutoStage1" / "work" / "ocrpkgs"


def workdir(stage):
    path = stage / "work"
    path.mkdir(parents=True, exist_ok=True)
    return path
