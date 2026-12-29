"""Names of the evaluated models. To benchmark another encoder, add it to ENCODERS here and to features/encoders.py."""

ENCODERS = ("colipri", "tangerine", "radjepa", "ctclip", "dinov3")
TUMOUR_NETWORKS = ("pai", "hosny")
NAMES = {"colipri": "COLIPRI", "tangerine": "TANGERINE", "radjepa": "Rad-JEPA-3D", "ctclip": "CT-CLIP",
         "dinov3": "DINOv3", "pai": "Pai lesion encoder", "hosny": "Hosny network"}

# Reference models, in the order of the tables.
#   stage_volume  overall stage and log GTV volume
#   C1            clinical variables and log GTV volume  (Clinical+Volume)
#   radiomics     107 PyRadiomics features of the GTV
#   C2            C1 and the 107 radiomic features       (Clinical+Volume+Radiomics)
#   pai, hosny    tumour-centred networks
REFERENCES = ("stage_volume", "C1", "radiomics", "C2", "pai", "hosny")
# Combined models: C3-<encoder> is C1 plus the encoder, C4-<encoder> is C2 plus the encoder,
# SV-<encoder> is stage_volume plus the encoder.
