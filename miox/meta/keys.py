####################################################################################################
#                                             keys.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/10/26                                                                                #
#                                                                                                  #
# Purpose: Key table: the standard metadata vocabulary. The NIfTI-MRS required and standard keys   #
#          are taken from the nifti-mrs package so the two never drift, plus the keys the standard #
#          does not define. Each entry carries the unit its value is stored in and the types it    #
#          takes.                                                                                  #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

from dataclasses import dataclass

from nifti_mrs.definitions import dimension_tags, nifti_mrs_version, required, standard_defined


#**************************************************************************************************#
#                                               Key                                                #
#**************************************************************************************************#
#                                                                                                  #
# One standard metadata key: its unit and type, its meaning and where it comes from.               #
#                                                                                                  #
#**************************************************************************************************#
@dataclass(frozen=True)
class Key:
    name: str
    unit: str | None
    """Unit the value is stored in under ``meta[name]`` (SI where the standard says so)."""
    type: tuple
    """Python types accepted, as in ``nifti_mrs.definitions`` (``(list, float)`` for arrays)."""
    doc: str
    origin: str
    """``nifti-mrs:required``, ``nifti-mrs:standard``, ``miox``, ``bids`` or ``dcm2niix``."""


#**************************************************************************************************#
#                                             KeyTable                                             #
#**************************************************************************************************#
#                                                                                                  #
# All standard keys by name: the NIfTI-MRS required and standard keys, then the keys the standard  #
# does not define. Also holds the NIfTI-MRS version and dimension tags it was built from.          #
#                                                                                                  #
#**************************************************************************************************#
class KeyTable(dict):
    # keys the NIfTI-MRS standard does not define
    MIOX = (
        Key(
            "FieldStrength",
            "T",
            (float,),
            "Static field strength, derived from SpectrometerFrequency and the gyromagnetic ratio "
            "of ResonantNucleus unless the file states it.",
            "miox",
        ),
        Key(
            "DwellTime",
            "s",
            (float,),
            "Time between consecutive complex samples of the FID; inverse of SpectralWidth.",
            "miox",
        ),
        Key(
            "DiffusionBValue",
            "s/mm^2",
            (list, float),
            "Diffusion weighting of each volume of an image.",
            "miox",
        ),
        Key(
            "DiffusionGradientOrientation",
            None,
            (list, float),
            "Diffusion gradient direction of each volume as a unit vector in RAS world "
            "coordinates; zero where the volume is not diffusion weighted.",
            "miox",
        ),
        Key(
            "NumberOfPoints",
            None,
            (int,),
            "Number of complex samples per FID.",
            "miox",
        ),
        Key(
            "ReferencePPM",
            "ppm",
            (float,),
            "Chemical shift the file assigns to 0 Hz in the data (SpectrometerFrequency): a signal "
            "at f Hz lies at ReferencePPM - f / SpectrometerFrequency.",
            "miox",
        ),
        Key(
            "NumberOfAverages",
            None,
            (int,),
            "Number of acquired averages (transients) per spectrum, before any combination.",
            "miox",
        ),
        Key(
            "H1ResonanceFrequency",
            "MHz",
            (float,),
            "Proton resonance frequency of the system, whatever nucleus the data was acquired on.",
            "miox",
        ),
        Key(
            "NumberOfReceiveChannels",
            None,
            (int,),
            "Receive channels of the system available for the acquisition.",
            "miox",
        ),
        Key(
            "EncodedMatrixSize",
            None,
            (list, int),
            "Matrix size of the encoded k-space (x, y, z), oversampling included.",
            "miox",
        ),
        Key(
            "EncodedFieldOfView",
            "mm",
            (list, float),
            "Field of view of the encoded k-space (x, y, z).",
            "miox",
        ),
        Key(
            "ReconMatrixSize",
            None,
            (list, int),
            "Matrix size of the reconstructed image (x, y, z).",
            "miox",
        ),
        Key(
            "ReconFieldOfView",
            "mm",
            (list, float),
            "Field of view of the reconstructed image (x, y, z).",
            "miox",
        ),
        Key(
            "EncodingLimits",
            None,
            (dict,),
            "Per encoding counter (kspace_encoding_step_1, slice, repetition, ...) its minimum, "
            "maximum and centre index.",
            "miox",
        ),
        Key(
            "KSpaceTrajectory",
            None,
            (str,),
            "Sampling trajectory of the readouts: cartesian, epi, radial, goldenangle, spiral or "
            "other.",
            "miox",
        ),
        Key("StudyID", None, (str,), "Identifier of the study (exam) on the scanner.", "miox"),
        Key("ScanDuration", "s", (float,), "Duration of the scan the scanner states.", "miox"),
        Key(
            "PatientAge", "years", (int, float, str),
            "Age of the patient at the examination: a number of years, or DICOM's age string "
            "(e.g. 040Y) when the file states it that way.",
            "miox",
        ),
        Key("PatientHeight", "m", (float,), "Height of the patient.", "miox"),
        Key(
            "StudyDateTime", None, (str,), "Date and time the study started (ISO 8601).", "miox"
        ),
        Key("StudyInstanceUID", None, (str,), "DICOM UID of the study.", "miox"),
        Key(
            "AccessionNumber", None, (int, str), "Accession number of the study order.", "miox"
        ),
        Key(
            "ReferringPhysicianName", None, (str,), "Name of the referring physician.", "miox"
        ),
        Key(
            "FrameOfReferenceUID", None, (str,),
            "DICOM UID of the spatial frame of reference the positions are given in.", "miox"
        ),
        Key(
            "GroupDelay", None, (float,),
            "Delay of the receiver's digital filter, in sampled points: the FID as acquired "
            "starts with these points before the signal.",
            "miox",
        ),
        Key("Solvent", None, (str,), "Solvent of the sample (NMR).", "miox"),
        Key("SampleTemperature", "K", (float,), "Temperature of the sample.", "miox"),
        Key(
            "IndirectReferencePPM", "ppm", (list, float),
            "Chemical shift at point N / 2 of each indirect frequency axis of a spectrum "
            "(frequency_indirect_0, 1, ...), as ReferencePPM is for the direct axis.",
            "miox",
        ),
        Key(
            "IndirectSpectralWidth", "Hz", (list, float),
            "Spectral width of each indirect frequency axis of a spectrum, in axis order.",
            "miox",
        ),
        Key(
            "SurfaceCRAS", "mm", (list, float),
            "Centre (c_ras) of the volume a FreeSurfer surface was made from: scanner RAS = the "
            "surface's tkr RAS + SurfaceCRAS.",
            "miox",
        ),
        Key(
            "ProtocolTimeResolution", None, (str,),
            "Unit of the onset and offset times of a stimulation protocol as the file states it "
            "(e.g. msec, Volumes).",
            "miox",
        ),
        Key("SampleID", None, (str,), "Identifier of the sample as the instrument names it.",
            "miox"),
        Key(
            "RelaxationFitAmplitude", None, (list, float),
            "Amplitude of each exponential component of a relaxation decay as the vendor's fit "
            "reports it, in the signal's unit.",
            "miox",
        ),
        Key(
            "RelaxationFitTime", "s", (list, float),
            "Relaxation time of each exponential component of a decay (T2 for an echo train, T1 "
            "for a recovery) as the vendor's fit reports it.",
            "miox",
        ),
        Key(
            "RelaxationFitOffset", None, (float,),
            "Constant offset of the vendor's fit of a relaxation decay, in the signal's unit.",
            "miox",
        ),
        Key(
            "VolumeLocalizationTechnique", None, (str,),
            "Technique that localises the spectroscopy volume as the file names it (DICOM "
            "(0018,9054): PRESS, STEAM, ISIS, SLASER, ..., or the vendor's own name).",
            "miox",
        ),
        Key(
            "MRSpectroscopyAcquisitionType", None, (str,),
            "Spatial extent of the spectroscopy acquisition (DICOM (0018,9200): SINGLE_VOXEL, "
            "ROW, PLANE, VOLUME).",
            "miox",
        ),
        Key(
            "Decoupling", None, (str,),
            "Whether decoupling was applied during acquisition (DICOM (0018,9059): YES, NO).",
            "miox",
        ),
        Key(
            "RFPulseName", None, (list, str),
            "Names of the RF pulses the sequence plays, in the order the protocol lists them.",
            "miox",
        ),
        Key("SeriesInstanceUID", None, (str,), "DICOM UID of the series.", "miox"),
        Key(
            "OperatorsName", None, (str,),
            "Operator who ran the scan, as the file names them: a name, initials or the login "
            "of the console.",
            "miox",
        ),
        Key(
            "ReceiverGain", None, (float,),
            "Receiver gain on the instrument's own scale: a factor on Bruker spectrometers, dB "
            "on Varian and Magritek.",
            "miox",
        ),
        Key(
            "SliceGap", "mm", (float,),
            "Gap between adjacent slices: SpacingBetweenSlices less SliceThickness (negative "
            "where the slices overlap).",
            "miox",
        ),
        Key(
            "SliceDistanceFactor", None, (float,),
            "Siemens distance factor: the gap between adjacent slices (2D) or slabs (3D) as a "
            "fraction of their thickness.",
            "miox",
        ),
        Key(
            "PerformingPhysicianName", None, (str,),
            "Performing physician as the file names them (DICOM (0008,1050)).",
            "miox",
        ),
        Key(
            "AnalogReceiverGain", None, (float,),
            "GE analog receive gain (R1), as stated.",
            "miox",
        ),
        Key(
            "DigitalReceiverGain", None, (float,),
            "GE digital receive gain (R2), as stated.",
            "miox",
        ),
        Key("TransmitGain", None, (float,), "GE transmit gain (TG), as stated.", "miox"),
        Key(
            "AutoPrescanAnalogReceiverGain", None, (float,),
            "GE analog receive gain (R1) the auto prescan found, as stated.",
            "miox",
        ),
        Key(
            "AutoPrescanDigitalReceiverGain", None, (float,),
            "GE digital receive gain (R2) the auto prescan found, as stated.",
            "miox",
        ),
        Key(
            "AutoPrescanTransmitGain", None, (float,),
            "GE transmit gain (TG) the auto prescan found, as stated.",
            "miox",
        ),
        Key(
            "AutoPrescanFrequency", "MHz", (float,),
            "GE centre frequency the auto prescan found.",
            "miox",
        ),
        Key(
            "LockLoopGain", "dB", (float,),
            "Loop gain of the lock regulator (Bruker LGAIN).",
            "miox",
        ),
        Key(
            "ReceiverGainSetting", None, (int,),
            "Siemens receiver gain setting of the protocol (sRXSPEC.lGain), as stated.",
            "miox",
        ),
        Key(
            "DataOwner", None, (str,),
            "Owner of the data as the file names it (JCAMP-DX OWNER).",
            "miox",
        ),
        Key(
            "SeriesInstanceUIDRoot", None, (str,),
            "Root of the series UIDs of a measurement (ISMRMRD seriesInstanceUIDRoot).",
            "miox",
        ),
        Key(
            "PatientLOID", None, (str,),
            "Siemens ID of the patient in the scanner's database (LOID), as stated.",
            "miox",
        ),
        Key(
            "StudyLOID", None, (str,),
            "Siemens ID of the study in the scanner's database (LOID), as stated.",
            "miox",
        ),
        Key(
            "SeriesLOID", None, (str,),
            "Siemens ID of the series in the scanner's database (LOID), as stated.",
            "miox",
        ),
    )

    # BIDS MRI sidecar fields without a NIfTI-MRS or MIOX counterpart: name, unit, types, meaning
    BIDS_MRI = (
        ("Modality", None, (str,), "Imaging modality, e.g. MR."),
        ("SeriesDescription", None, (str,), "Free-text description of the series."),
        ("SeriesNumber", None, (int,), "Number of the series in the session."),
        ("AcquisitionNumber", None, (int,), "Number of the acquisition within the series."),
        ("AcquisitionTime", None, (str,), "Time of day the acquisition started, hh:mm:ss.ffffff."),
        ("ImageType", None, (list, str), "DICOM image type values (e.g. ORIGINAL, PRIMARY, M)."),
        ("StudyDescription", None, (str,), "Free-text description of the study."),
        ("ProcedureStepDescription", None, (str,), "Description of the procedure step."),
        ("StationName", None, (str,), "Name of the scanner station."),
        ("InstitutionalDepartmentName", None, (str,), "Department of the institution."),
        ("BodyPart", None, (str,), "Body part examined."),
        ("SliceThickness", "mm", (float,), "Nominal slice thickness."),
        ("SpacingBetweenSlices", "mm", (float,), "Distance between centres of adjacent slices."),
        ("MRAcquisitionType", None, (str,), "2D or 3D acquisition."),
        ("ScanningSequence", None, (str,), "DICOM scanning sequence (e.g. SE, GR, EP)."),
        ("SequenceVariant", None, (str,), "DICOM sequence variant (e.g. SK, SP)."),
        ("ScanOptions", None, (str,), "DICOM scan options (e.g. FS, PFP)."),
        ("PulseSequenceType", None, (str,), "General type of the pulse sequence."),
        ("PixelBandwidth", "Hz", (float,), "Receiver bandwidth per pixel."),
        ("PercentPhaseFOV", "%", (float,), "Phase field of view relative to the readout one."),
        ("PercentSampling", "%", (float,), "Fraction of acquisition matrix lines sampled."),
        ("AcquisitionMatrixPE", None, (int,), "Acquired phase-encoding lines."),
        ("ReconMatrixPE", None, (int,), "Reconstructed phase-encoding lines."),
        ("PhaseEncodingSteps", None, (int,), "Number of phase-encoding steps."),
        ("PhaseEncodingDirection", None, (str,), "Phase-encoding axis and sign (i, j, k, -)."),
        ("InPlanePhaseEncodingDirectionDICOM", None, (str,), "ROW or COL, as DICOM states it."),
        ("ParallelReductionFactorInPlane", None, (float,), "In-plane acceleration factor."),
        ("ParallelReductionFactorOutOfPlane", None, (float,), "Slice acceleration factor."),
        ("MultibandAccelerationFactor", None, (float,), "Simultaneous multi-slice factor."),
        ("PartialFourier", None, (float,), "Fraction of k-space sampled (partial Fourier)."),
        ("EchoTrainLength", None, (int,), "Echoes per excitation."),
        ("EchoNumber", None, (int,), "Index of the echo in a multi-echo acquisition."),
        ("EffectiveEchoSpacing", "s", (float,), "Effective echo spacing (sampling interval)."),
        ("TotalReadoutTime", "s", (float,), "Readout time used for distortion correction."),
        ("SliceTiming", "s", (list, float), "Acquisition time of each slice from volume start."),
        ("DelayTime", "s", (float,), "Pause after each volume."),
        ("AcquisitionDuration", "s", (float,), "Duration of the acquisition."),
        ("SAR", "W/kg", (float,), "Specific absorption rate."),
        ("TablePosition", "mm", (list, float), "Table position."),
        ("ShimSetting", None, (list, float), "Shim currents, vendor units."),
        ("CoilCombinationMethod", None, (str,), "How the coil channels were combined."),
        ("MatrixCoilMode", None, (str,), "Coil acceleration mode (e.g. GRAPPA)."),
        ("NonlinearGradientCorrection", None, (bool,), "Gradient non-linearity corrected."),
        ("MTState", None, (bool,), "Magnetisation transfer pulse used."),
        ("SpoilingState", None, (bool,), "Spoiling used."),
        ("ImageOrientationPatientDICOM", None, (list, float), "DICOM ImageOrientationPatient."),
    )
    # fields dcm2niix writes beyond BIDS: name, unit, types, meaning
    DCM2NIIX = (
        ("AcquisitionDateTime", None, (str,), "Date and time the acquisition started, ISO 8601."),
        ("BaseResolution", None, (int,), "Siemens readout matrix size."),
        ("TxRefAmp", "V", (float,), "Siemens transmitter reference amplitude."),
        ("PhaseResolution", None, (float,), "Siemens phase resolution relative to readout."),
        ("PhaseOversampling", None, (float,), "Siemens phase oversampling fraction."),
        ("VendorReportedEchoSpacing", "s", (float,), "Echo spacing as the vendor reports it."),
        ("DerivedVendorReportedEchoSpacing", "s", (float,),
         "Echo spacing from the bandwidth per pixel, acceleration and oversampling."),
        ("BandwidthPerPixelPhaseEncode", "Hz", (float,), "Bandwidth per pixel, phase encoding."),
        ("RefLinesPE", None, (int,), "Siemens reference lines for parallel imaging."),
        ("Interpolation2D", None, (int,), "Siemens in-plane interpolation switch."),
        ("ConsistencyInfo", None, (str,), "Siemens software baseline of the protocol."),
        ("PulseSequenceDetails", None, (str,), "Siemens sequence file name."),
        ("WipMemBlock", None, (str,), "Siemens work-in-progress sequence free text."),
        ("CoilString", None, (str,), "Receive coil name when it differs from the elements."),
        ("ReceiveCoilActiveElements", None, (str,), "Receive coil elements used."),
        ("ImageOrientationText", None, (str,), "Siemens slice orientation text (Tra, Sag>Cor)."),
        ("ImageTypeText", None, (list, str), "Siemens XA image type text values."),
        ("PhaseEncodingAxis", None, (str,), "Phase-encoding axis (i, j) when the sign is unknown."),
        ("PhaseEncodingDirectionDisplayed", None, (str,), "UIH phase-encoding direction text."),
        ("PhaseEncodingPolarityGE", None, (str,), "GE phase-encoding polarity, Flipped/Unflipped."),
        ("PrescanReuseString", None, (str,), "GE prescan reuse settings."),
        ("InternalPulseSequenceName", None, (str,), "GE internal pulse sequence name."),
        ("PulseSequenceName", None, (str,), "Pulse sequence name when SequenceName is stated too."),
        ("NumberOfKSpaceTrajectories", None, (int,), "Number of k-space trajectories."),
        ("FrequencyEncodingSteps", None, (int,), "Frequency-encoding steps."),
        ("PhaseEncodingStepsOutOfPlane", None, (int,), "Out-of-plane phase-encoding steps."),
        ("PartialFourierEnabled", None, (str,), "Philips: partial matrix scanned (YES)."),
        ("PhaseEncodingStepsNoPartialFourier", None, (int,),
         "Phase-encoding steps before partial Fourier (Philips)."),
        ("ParallelAcquisitionTechnique", None, (str,), "Parallel imaging technique (SENSE, ...)."),
        ("PartialFourierDirection", None, (str,), "Partial Fourier direction."),
        ("SpoilingType", None, (str,), "Spoiling type (RF, GRADIENT, COMBINED)."),
        ("DiffusionScheme", None, (str,), "Siemens diffusion scheme (Bipolar, Monopolar)."),
        ("WaterFatShift", "pixels", (float,), "Philips water-fat shift."),
        ("EstimatedEffectiveEchoSpacing", "s", (float,),
         "Philips effective echo spacing estimated from the water-fat shift."),
        ("EstimatedTotalReadoutTime", "s", (float,),
         "Philips readout time estimated from the water-fat shift."),
        ("PhilipsRescaleSlope", None, (float,), "Philips RescaleSlope of the stored values."),
        ("PhilipsRescaleIntercept", None, (float,), "Philips RescaleIntercept of stored values."),
        ("PhilipsScaleSlope", None, (float,), "Philips private scale slope (2005,100E)."),
        ("UsePhilipsFloatNotDisplayScaling", None, (int,),
         "1 when values are floating point (stored / (RescaleSlope * ScaleSlope))."),
        ("PhilipsRWVSlope", None, (float,), "Philips real-world value slope."),
        ("PhilipsRWVIntercept", None, (float,), "Philips real-world value intercept."),
        ("Units", None, (str,), "Unit of the voxel values (e.g. Hz for a field map)."),
        ("ImageComments", None, (str,), "Free-text image comments."),
    )

    def __init__(self):
        super().__init__()
        self.nifti_mrs_version = tuple(nifti_mrs_version)
        self.dim_tags = tuple(dimension_tags)
        self._add_nifti_mrs(required, "nifti-mrs:required")
        self._add_nifti_mrs(standard_defined, "nifti-mrs:standard")
        self.update({key.name: key for key in self.MIOX})
        for name, unit, kind, doc in self.BIDS_MRI:
            self[name] = Key(name, unit, kind, doc, "bids")
        for name, unit, kind, doc in self.DCM2NIIX:
            self[name] = Key(name, unit, kind, doc, "dcm2niix")

    def _add_nifti_mrs(self, definitions: dict, origin: str) -> None:
        for name, definition in definitions.items():
            self[name] = Key(
                name=name,
                unit=definition.units,
                type=definition.type,
                doc=definition.doc,
                origin=origin,
            )
