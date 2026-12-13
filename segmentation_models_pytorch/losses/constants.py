#: Binary segmentation assigns each pixel to the foreground (1) or
#: background (0). The target has shape ``(N, H, W)`` and the model output
#: has shape ``(N, 1, H, W)``, where N is the batch size and H and W are
#: the image height and width.
BINARY_MODE: str = "binary"

#: Multiclass segmentation assigns each pixel to exactly one of C classes.
#: The target has shape ``(N, H, W)`` and stores one class index per pixel,
#: from 0 to C - 1. The model output has shape ``(N, C, H, W)``, with one
#: channel per class.
MULTICLASS_MODE: str = "multiclass"

#: Multilabel segmentation lets each pixel belong to zero or more classes.
#: The target and model output both have shape ``(N, C, H, W)``, where N is
#: the batch size and C is the number of classes. Each target channel is a
#: binary mask for one class. For example, a pixel belonging to the first
#: and third of three classes has target values ``[1, 0, 1]`` across channels.
MULTILABEL_MODE: str = "multilabel"
