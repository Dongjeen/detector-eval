# Data sources

**Images** (`images/`, 20 forks and 20 scissors) come from Microsoft's
[Azure-Samples/cognitive-services-sample-data-files](https://github.com/Azure-Samples/cognitive-services-sample-data-files/tree/master/CustomVision/ObjectDetection/Images),
used in the Custom Vision object detection quickstart. MIT License, Copyright (c) Microsoft Corporation.

**Ground-truth boxes** (`annotations.json`) are the `fork_image_regions` and `scissors_image_regions`
values from the same quickstart
([Microsoft Learn](https://learn.microsoft.com/azure/ai-services/custom-vision-service/quickstarts/object-detection)),
converted to one JSON file. Box format: normalised `[left, top, width, height]`.
