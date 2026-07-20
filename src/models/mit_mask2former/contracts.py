"""Locked contracts shared by the plain MiT-B0 Mask2Former baseline."""

MIT_B0_OUTPUT_CHANNELS = (32, 64, 160, 256)
MIT_OUTPUT_STRIDES = (4, 8, 16, 32)
ROAD_DAMAGE_CLASSES = (
    "D00",
    "D01",
    "D0w0",
    "D10",
    "D11",
    "D20",
    "D40",
    "D43",
    "D44",
    "D50",
)
ROAD_DAMAGE_NUM_THINGS_CLASSES = len(ROAD_DAMAGE_CLASSES)
MASK2FORMER_NUM_QUERIES = 100
