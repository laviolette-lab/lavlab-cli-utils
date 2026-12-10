# SPDX-FileCopyrightText: 2026-present LavLab <domurphy@mcw.edu>
#
# SPDX-License-Identifier: MIT
"""Tests for lavlab.seg -- skipped if pydicom isn't installed."""

import json
import os
import subprocess

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pydicom = pytest.importorskip("pydicom")

from lavlab.seg import (  # noqa: E402
    dcmseg_to_nifti,
    flip_based_on_affine,
    format_output_path,
    get_affine_from_nifti,
    nifti_to_dcmseg,
    _get_dicom_seg_affine,
)


def _image(size=(4, 4, 2), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    arr = np.zeros(size, dtype=np.uint8)
    affine = np.diag([-spacing[0], -spacing[1], spacing[2], 1.0])
    affine[:3, 3] = [-origin[0], -origin[1], origin[2]]
    return nib.Nifti1Image(arr, affine)


def _write_nii_from_zyx(path, data):
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(data.transpose(2, 1, 0), affine), path)


def _write_synthetic_series(dicom_dir, rows=8, cols=8, slices=3):
    """Write a minimal-but-valid CT series, one file per slice."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    series_uid = generate_uid()
    study_uid = generate_uid()
    frame_of_reference_uid = generate_uid()
    sop_class = "1.2.840.10008.5.1.4.1.1.2"  # CT Image Storage

    for z in range(slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        path = str(dicom_dir / f"slice{z}.dcm")
        ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = sop_class
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_of_reference_uid
        ds.Modality = "CT"
        ds.PatientID = "TEST"
        ds.PatientName = "Test^Patient"
        ds.PatientBirthDate = ""
        ds.PatientSex = ""
        ds.StudyDate = "20260101"
        ds.StudyTime = "000000"
        ds.StudyID = "1"
        ds.AccessionNumber = ""
        ds.ReferringPhysicianName = ""
        ds.SeriesNumber = 1
        ds.Rows = rows
        ds.Columns = cols
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = 1.0
        ds.ImagePositionPatient = [0.0, 0.0, float(z)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.InstanceNumber = z + 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.PixelData = np.zeros((rows, cols), dtype=np.int16).tobytes()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(path, enforce_file_format=True)


def test_nifti_to_dcmseg_round_trips_through_dcmseg_to_nifti(tmp_path):
    """A mask written out as DICOM SEG and read back must match exactly."""
    rows, cols, slices = 8, 8, 3
    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()
    _write_synthetic_series(dicom_dir, rows, cols, slices)

    mask = np.zeros((slices, rows, cols), dtype=np.uint8)
    mask[1, 2:5, 2:5] = 1
    mask_path = tmp_path / "mask.nii.gz"
    _write_nii_from_zyx(mask_path, mask)

    seg_path = tmp_path / "out_seg.dcm"
    nifti_to_dcmseg(
        str(mask_path),
        str(dicom_dir),
        str(seg_path),
        segment_label="TestSeg",
        patient_comment="pytest round trip",
    )

    written = pydicom.dcmread(str(seg_path))
    assert written.Modality == "SEG"
    assert written.PatientComments == "pytest round trip"

    out_dir = tmp_path / "roundtrip"
    out_paths = dcmseg_to_nifti(str(seg_path), str(mask_path), str(out_dir))
    assert len(out_paths) == 1

    recovered_image = nib.load(out_paths[0])
    recovered_xyz = np.asanyarray(recovered_image.dataobj)
    recovered = recovered_xyz.transpose(2, 1, 0)
    assert np.array_equal(recovered > 0, mask > 0)
    assert np.allclose(recovered_image.affine, nib.load(str(mask_path)).affine)
    direction = recovered_image.affine[:3, :3]
    direction /= np.linalg.norm(direction, axis=0)
    assert np.allclose(direction.T @ direction, np.eye(3), atol=1e-6)

    no_reference_dir = tmp_path / "no_reference"
    no_reference_paths = dcmseg_to_nifti(str(seg_path), None, str(no_reference_dir))
    assert len(no_reference_paths) == 1
    no_reference_image = nib.load(no_reference_paths[0])
    no_reference_xyz = np.asanyarray(no_reference_image.dataobj)
    assert np.array_equal(no_reference_xyz.transpose(2, 1, 0) > 0, mask > 0)
    assert np.allclose(no_reference_image.affine, nib.load(str(mask_path)).affine)


def test_dcmseg_to_nifti_without_reference_uses_seg_shape_and_geometry(tmp_path):
    rows, cols, slices = 6, 10, 3
    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()
    _write_synthetic_series(dicom_dir, rows, cols, slices)

    # Exercise non-unit pixel/slice spacing and a rotated in-plane orientation.
    root_half = np.sqrt(0.5)
    orientation = [root_half, root_half, 0, -root_half, root_half, 0]
    for z, path in enumerate(sorted(dicom_dir.glob("*.dcm"))):
        source = pydicom.dcmread(path)
        source.ImageOrientationPatient = orientation
        source.PixelSpacing = [2.0, 3.0]
        source.SliceThickness = 2.5
        source.SpacingBetweenSlices = 2.5
        source.ImagePositionPatient = [10.0 + 0.5 * z, 20.0 - 0.25 * z, z * 2.5]
        source.save_as(path, enforce_file_format=True)

    mask = np.ones((slices, rows, cols), dtype=np.uint8)
    mask[2, 5:7, 4:6] = 2
    mask_path = tmp_path / "labels.nii.gz"
    _write_nii_from_zyx(mask_path, mask)
    template = {
        "segments": [
            {
                "label": label,
                "category": {
                    "value": "123037004",
                    "scheme": "SCT",
                    "meaning": "Anatomical Structure",
                },
                "type": {
                    "value": code,
                    "scheme": "99TEST",
                    "meaning": label,
                },
                "algorithm_type": "MANUAL",
            }
            for label, code in (("First", "1"), ("Second", "2"))
        ]
    }
    template_path = tmp_path / "segments.json"
    template_path.write_text(json.dumps(template), encoding="utf-8")
    seg_path = tmp_path / "seg.dcm"
    nifti_to_dcmseg(
        str(mask_path), str(dicom_dir), str(seg_path), template_path=str(template_path)
    )

    seg = pydicom.dcmread(seg_path)
    assert seg.Rows == rows
    assert seg.Columns == cols
    assert [
        item.SegmentNumber for item in seg.SegmentSequence if item.SegmentNumber
    ] == [1, 2]

    output_dir = tmp_path / "nifti"
    output_paths = dcmseg_to_nifti(str(seg_path), None, str(output_dir))
    assert {os.path.basename(path) for path in output_paths} == {
        "seg_1_First.nii.gz",
        "seg_2_Second.nii.gz",
    }

    expected_affine = np.array(
        [
            [-root_half * 3, root_half * 2, -0.5, -10],
            [-root_half * 3, -root_half * 2, 0.25, -20],
            [0, 0, 2.5, 0],
            [0, 0, 0, 1],
        ]
    )
    assert len(output_paths) == 2
    for path, segment_number in zip(output_paths, (1, 2), strict=True):
        image = nib.load(path)
        output_data = np.asanyarray(image.dataobj).transpose(2, 1, 0)
        assert image.shape == (cols, rows, slices)
        assert output_data.dtype == np.uint8
        assert np.array_equal(output_data > 0, mask == segment_number)
        assert np.allclose(image.affine, expected_affine)


def test_dcmseg_to_nifti_without_reference_requires_seg_geometry(
    tmp_path, monkeypatch
):
    import lavlab.seg as seg_module

    class SegWithoutGeometry:
        def get_source_image_uids(self):
            return []

    seg_path = tmp_path / "seg.dcm"
    seg_path.touch()
    monkeypatch.setattr(seg_module, "read_seg", lambda _path: SegWithoutGeometry())

    with pytest.raises(ValueError, match="DICOM SEG geometry is unavailable"):
        dcmseg_to_nifti(str(seg_path), None, str(tmp_path / "out"))


def _seg_geometry_dataset(positions, orientations=None):
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence

    shared = Dataset()
    orientation = Dataset()
    orientation.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    measures = Dataset()
    measures.PixelSpacing = [1, 1]
    measures.SpacingBetweenSlices = 1
    shared.PlaneOrientationSequence = Sequence([orientation])
    shared.PixelMeasuresSequence = Sequence([measures])

    frames = []
    source_uids = []
    for index, position in enumerate(positions):
        frame = Dataset()
        frame_position = Dataset()
        frame_position.ImagePositionPatient = position
        frame.PlanePositionSequence = Sequence([frame_position])
        derivation = Dataset()
        source_image = Dataset()
        source_image.ReferencedSOPInstanceUID = f"1.2.3.{index + 1}"
        derivation.SourceImageSequence = Sequence([source_image])
        frame.DerivationImageSequence = Sequence([derivation])
        if orientations:
            frame_orientation = Dataset()
            frame_orientation.ImageOrientationPatient = orientations[index]
            frame.PlaneOrientationSequence = Sequence([frame_orientation])
        frames.append(frame)
        source_uids.append(source_image.ReferencedSOPInstanceUID)

    seg = Dataset()
    seg.SharedFunctionalGroupsSequence = Sequence([shared])
    seg.PerFrameFunctionalGroupsSequence = Sequence(frames)
    return seg, source_uids


def test_dicom_seg_affine_rejects_irregular_slice_spacing():
    seg, source_uids = _seg_geometry_dataset(
        [[0, 0, 0], [0, 0, 1], [0, 0, 3]]
    )

    with pytest.raises(ValueError, match="slice positions are irregular"):
        _get_dicom_seg_affine(seg, source_uids)


def test_dicom_seg_affine_rejects_inconsistent_frame_orientation():
    seg, source_uids = _seg_geometry_dataset(
        [[0, 0, 0], [0, 0, 1]],
        orientations=[[1, 0, 0, 0, 1, 0], [0, 1, 0, -1, 0, 0]],
    )

    with pytest.raises(ValueError, match="inconsistent orientations"):
        _get_dicom_seg_affine(seg, source_uids)


def test_onefile_binary_seg_conversions_when_configured(tmp_path):
    binary = os.environ.get("LAVLAB_BINARY")
    if not binary:
        pytest.skip("LAVLAB_BINARY is not set")

    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()
    _write_synthetic_series(dicom_dir)
    mask = np.zeros((3, 8, 8), dtype=np.uint8)
    mask[1, 2:4, 3:5] = 1
    mask_path = tmp_path / "mask.nii.gz"
    _write_nii_from_zyx(mask_path, mask)
    seg_path = tmp_path / "seg.dcm"

    subprocess.run(
        [
            binary,
            "seg",
            "nii2dcm",
            str(mask_path),
            str(dicom_dir),
            "--out",
            str(seg_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert pydicom.dcmread(seg_path).Modality == "SEG"

    output_dir = tmp_path / "nifti"
    subprocess.run(
        [
            binary,
            "seg",
            "dcm2nii",
            str(seg_path),
            str(mask_path),
            "--out",
            str(output_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    outputs = list(output_dir.glob("*.nii.gz"))
    assert len(outputs) == 1
    assert nib.load(outputs[0]).shape == (8, 8, 3)


def test_format_output_path():
    path = format_output_path("/out", "case01", "Prostate")
    assert path == "/out/case01_Prostate.nii.gz"


def test_format_output_path_disambiguates_segment_number():
    path = format_output_path("/out", "case01", "Mass", 2)
    assert path == "/out/case01_2_Mass.nii.gz"


def test_format_output_path_sanitizes_unsafe_segment_name():
    # A DICOM CodeMeaning can contain slashes/parens/etc.; those must not
    # land in the path as literal separators (an unintended nested dir)
    # or otherwise break the write.
    path = format_output_path("/out", "case01", "Gleason 3+4=7 (prostate/left)")
    assert "/" not in os.path.relpath(path, "/out")
    assert path.startswith("/out/case01_")
    assert path.endswith(".nii.gz")


def test_format_output_path_empty_segment_name_falls_back():
    path = format_output_path("/out", "case01", "///")
    assert path == "/out/case01_segment.nii.gz"


def test_get_affine_from_nifti_returns_image_affine():
    img = _image()
    affine = get_affine_from_nifti(img)
    assert affine.shape == (4, 4)
    assert np.array_equal(affine, img.affine)


def test_flip_based_on_affine_same_orientation_is_noop():
    img = _image()
    data = np.arange(4 * 4 * 2).reshape((4, 4, 2))
    flipped, affine = flip_based_on_affine(data, img.affine, img.affine)
    assert np.array_equal(flipped, data)
    assert np.array_equal(affine, img.affine)


def test_flip_based_on_affine_reverses_mismatched_axis_and_updates_affine():
    ref = _image()
    source_affine = ref.affine.copy()
    source_affine[0, 0] *= -1
    data = np.arange(4 * 4 * 2).reshape((4, 4, 2))

    flipped, affine = flip_based_on_affine(data, source_affine, ref.affine)

    assert np.array_equal(flipped, np.flip(data, axis=0))
    assert nib.aff2axcodes(affine) == nib.aff2axcodes(ref.affine)


def test_flip_based_on_affine_reverses_through_plane_axis():
    ref = _image()
    source_affine = ref.affine.copy()
    source_affine[2, 2] *= -1
    data = np.arange(4 * 4 * 2).reshape((4, 4, 2))

    flipped, affine = flip_based_on_affine(data, source_affine, ref.affine)

    assert np.array_equal(flipped, np.flip(data, axis=2))
    assert nib.aff2axcodes(affine) == nib.aff2axcodes(ref.affine)


def test_dcmseg_to_nifti_missing_dicom_seg_raises(tmp_path):
    ref_nii = tmp_path / "ref.nii.gz"
    nib.save(_image(), ref_nii)

    with pytest.raises(FileNotFoundError):
        dcmseg_to_nifti(
            str(tmp_path / "missing.dcm"), str(ref_nii), str(tmp_path / "out")
        )


def test_dcmseg_to_nifti_missing_supplied_reference_nifti_raises(tmp_path):
    fake_seg = tmp_path / "seg.dcm"
    fake_seg.write_bytes(b"not a real dicom seg")

    with pytest.raises(FileNotFoundError):
        dcmseg_to_nifti(
            str(fake_seg), str(tmp_path / "missing.nii.gz"), str(tmp_path / "out")
        )


def test_nifti_to_dcmseg_missing_mask_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        nifti_to_dcmseg(
            str(tmp_path / "missing.nii.gz"),
            str(tmp_path),
            str(tmp_path / "out.dcm"),
        )


def test_nifti_to_dcmseg_missing_reference_dir_raises(tmp_path):
    mask = tmp_path / "mask.nii.gz"
    nib.save(_image(), mask)

    with pytest.raises(FileNotFoundError):
        nifti_to_dcmseg(
            str(mask),
            str(tmp_path / "no_such_dir"),
            str(tmp_path / "out.dcm"),
        )


def test_nifti_to_dcmseg_empty_reference_dir_raises(tmp_path):
    mask = tmp_path / "mask.nii.gz"
    nib.save(_image(), mask)
    empty_dir = tmp_path / "dicom"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        nifti_to_dcmseg(str(mask), str(empty_dir), str(tmp_path / "out.dcm"))
