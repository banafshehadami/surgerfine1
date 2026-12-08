"""Procedural knowledge given to the VLM.

All statistics below were computed on the TRAINING videos only (video01-40),
so no validation/test information leaks into the prompt.
"""
from surgrefine.cholec80 import ALLOWED_TRANSITIONS, PHASES, TOOLS

PHASE_DESC = {
    "Preparation": "trocars are inserted and the camera inspects the abdomen; little or no dissection yet",
    "CalotTriangleDissection": "hook and grasper dissect the hepatocystic (Calot) triangle to expose the cystic duct and cystic artery",
    "ClippingCutting": "a clip applier places metal clips on the cystic duct and artery, then scissors cut between the clips",
    "GallbladderDissection": "the gallbladder is detached from the liver bed, usually with the electrocautery hook",
    "GallbladderPackaging": "the detached gallbladder is put into a retrieval (specimen) bag",
    "CleaningCoagulation": "the liver bed is irrigated / suctioned and bleeding points are coagulated, often with bipolar forceps",
    "GallbladderRetraction": "the specimen bag containing the gallbladder is pulled out through a trocar",
}

# P(phase | tool visible) on training videos, in percent (only informative entries).
TOOL_CUES = [
    "Clipper visible -> ClippingCutting in 93% of training frames",
    "Scissors visible -> ClippingCutting 83%",
    "Hook visible -> CalotTriangleDissection 61%, GallbladderDissection 38% (almost never in later phases)",
    "SpecimenBag visible -> GallbladderPackaging 47%, CleaningCoagulation 36%, GallbladderRetraction 17% (never before packaging)",
    "Bipolar visible -> CleaningCoagulation 54%, GallbladderDissection 21%, CalotTriangleDissection 15%",
    "Irrigator visible -> CleaningCoagulation 60%, CalotTriangleDissection 19%, GallbladderDissection 17%",
    "Grasper is visible in every phase and is not informative",
]

# Minimum / typical durations of ground-truth phase segments on training videos (seconds).
DURATION_NOTES = [
    "CalotTriangleDissection segments last at least 5 minutes (median 11 min)",
    "GallbladderDissection segments last at least about 3 minutes (shortest 171 s, median 8 min)",
    "ClippingCutting usually lasts 1.5-5 minutes (shortest 44 s)",
    "GallbladderPackaging, CleaningCoagulation: usually 1-2 minutes (shortest about 30-40 s)",
    "GallbladderRetraction is often short: median 62 s, sometimes only 5-30 s",
    "Preparation is short (median 79 s) and is missing in about a quarter of videos",
]


def workflow_text() -> str:
    lines = ["Allowed phase order (a phase can only be followed by itself or by these):"]
    for p in PHASES:
        lines.append(f"  {p} -> {', '.join(ALLOWED_TRANSITIONS[p])}")
    lines.append("The first four phases happen once, in order. After GallbladderDissection, the last three phases may alternate.")
    return "\n".join(lines)


def rules_text() -> str:
    return "\n".join([
        workflow_text(),
        "",
        "Instrument cues (from training data):",
        *[f"  - {c}" for c in TOOL_CUES],
        "",
        "Typical durations (from training data):",
        *[f"  - {c}" for c in DURATION_NOTES],
    ])


def phase_list_text() -> str:
    return "\n".join(f"  - {p}: {PHASE_DESC[p]}" for p in PHASES)


__all__ = ["PHASES", "TOOLS", "PHASE_DESC", "TOOL_CUES", "DURATION_NOTES",
           "workflow_text", "rules_text", "phase_list_text"]
