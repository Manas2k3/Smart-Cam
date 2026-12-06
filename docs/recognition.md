# Local recognition

Smart-Cam detects cows as a category. It can also compare tracked dogs and people with local reference images and use a local bag-and-bottle cue profile to flag possible milk deliveries. Names come from the reference folder names. Two matching observations on the same track are required for a named alert. An uncertain match remains a generic dog or person detection. Recognition uses the same calibrated zone and dwell setting as regular Smart-Cam alerts. A named match or a delivery cue can produce a follow-up to an earlier generic alert.

## Enroll references

Create `.runtime/recognition` with the parts you want to enable:

```text
.runtime/recognition/
  pets/Your Dog/*.jpg
  people/Your Visitor/*.jpg
  models/
    rfdetr-small.onnx
    pet-recognition-base.onnx
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
  delivery-profile.json
```

- **Dogs.** Include clear photos of one dog at a time, covering several angles and lighting conditions. Pet matching needs RF-DETR and the pet embedding model. Save RF-DETR's `detection/model.onnx` as `rfdetr-small.onnx` and save the pet embedding ONNX file as `pet-recognition-base.onnx`. [RF-DETR export](https://huggingface.co/open-noodle/rfdetr-small/tree/main/detection) · [Pet embedding model](https://huggingface.co/open-noodle/pet-recognition-base)
- **People.** Use portraits with a single clear face. For an existing 112 × 112 SFace-aligned crop, prefix its filename with `aligned-`. Person matching needs the YuNet and SFace models. [OpenCV model links](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html)
- **Milk delivery.** Add a fitted `delivery-profile.json` and `rfdetr-small.onnx` to enable the cue detector. The profile expects `features` in the order `bag_confidence`, `bottle_confidence`, `light_bag_fraction`, `light_bottle_fraction`, a matching array of numeric `coefficients`, and numeric `intercept` and `threshold`. The detector checks that the bag and bottle are near the same tracked person. The resulting alert describes a possible delivery.
- **Cows.** Cow detection uses the standard YOLO checkpoint. Use representative cow photos to check the model and include real gate clips when validating alerts at your camera angle.

The default directory is discovered on startup. Use `RECOGNITION_DIR` for a different local directory or `RECOGNITION_ENABLED=false` to turn off the reference matching. Recognition weights, photos, and video recordings should stay in local ignored paths. Smart-Cam keeps the snapshots for named matches, milk-delivery cues, and cow alerts local. The existing vision setting controls other event snapshots. Set `VLM_API_KEY=` in the launch environment for a fully local test run.

## Validate with recordings

Keep entire visits separate from your enrollment and cue-training footage. Run the same detector and gate rules against local clips without opening the camera, writing dashboard alerts, or calling a cloud API:

```sh
python -m src.tools.recognition_replay /path/to/a-held-out-visit.mp4
python -m src.tools.recognition_replay --full-frame --width 640 /path/to/a-held-out-visit.mp4
```

Omit `--full-frame` to use the calibrated gate. Use full-frame playback to inspect a clip with a different camera angle. Use `--width` to compare detection at a lower stream resolution. Validate with a separate visit from the enrolled person, a different visitor, a separate visit from the enrolled dog, another similar-looking dog, a cow visit, and an empty scene. A clip derived from a reference photo is useful as a pipeline check. Separate recordings are what test whether the recognition generalizes.
