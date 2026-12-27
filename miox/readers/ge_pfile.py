####################################################################################################
#                                           ge_pfile.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for GE P-files (.7). Spectroscopy sequences with a known layout are read as      #
#          MRS, every other P-file as raw k-space. The vendor header holds the named fields of the #
#          rdb header (GeRdbHeader).                                                               #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

# own
from miox.data import MRSData, RawData
from miox.readers.base import Reader, ReaderError
from miox.readers.ge_pfile_mrs import GePfileMrs
from miox.readers.ge_pfile_raw import GePfileRaw
from miox.readers.ge_rdb import GeRdbHeader
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                          GePfileReader                                           #
#**************************************************************************************************#
#                                                                                                  #
# Reads one P-file. Spectroscopy sequences with a known layout (GePfileMrs) give one MRSData per   #
# dataset the sequence holds (metabolites, _ref, _edited, ...); any other P-file is raw k-space    #
# (GePfileRaw), and so is a spectroscopy sequence with no layout here, with a note saying so. Keys #
# the rdb header's reading adds (study, series, station, scan duration, patient, stated field      #
# strength) are set on every dataset. A file shorter than its header is refused as truncated.      #
#                                                                                                  #
#**************************************************************************************************#
class GePfileReader(Reader):
    FORMATS = (Format.GE_PFILE,)
    SOURCE = "P-file header"
    STATED = ("FieldStrength",)  # stated in the header: replaces the one derived from frequency
    RDB_KEYS = (  # keys of the rdb header's reading
        "StudyID", "StudyDescription", "StationName", "SeriesDescription", "SeriesNumber",
        "PulseSequenceName", "ScanDuration", "AcquisitionDateTime", "PatientID", "PatientAge",
        "PatientWeight", "PatientPosition", "FieldStrength", "StudyDateTime", "StudyInstanceUID",
        "AccessionNumber", "ReferringPhysicianName", "SeriesInstanceUID", "OperatorsName",
        "SliceGap", "AnalogReceiverGain", "DigitalReceiverGain", "TransmitGain",
        "AutoPrescanAnalogReceiverGain", "AutoPrescanDigitalReceiverGain",
        "AutoPrescanTransmitGain", "AutoPrescanFrequency",
    )

    def read(self, sniff: Sniff) -> list[MRSData | RawData]:
        header = GeRdbHeader.from_file(sniff.path)
        size = sniff.path.stat().st_size
        if size < header.end:
            raise ReaderError(f"{sniff.path.name}: truncated: {size} bytes, the rdb header of "
                              f"revision {header.version:g} takes {header.end}")
        if not GePfileMrs.recognises(header.hdr):
            return GePfileRaw(sniff.path, header, self.provenance(sniff)).datasets()
        mrs = GePfileMrs(sniff.path, header.hdr, header.version, header.endian)
        reason = mrs.no_layout()
        if reason:
            note = (f"{reason}: the sequence has no spectroscopy layout here, so its frames are "
                    "given as acquired (raw k-space)")
            return GePfileRaw(sniff.path, header, self.provenance(sniff, (note,))).datasets()
        notes: list[str] = []
        with self.captured(notes):
            spectra = mrs.spectra()
        rdb = header.meta()
        datasets = []
        for s in spectra:
            spectrum_notes = notes + s.notes
            data, tags = self.without_zero_indices(s.data, s.tags, spectrum_notes)
            d = self.dataset(sniff, data, s.dwelltime, s.values, header.values,
                             sniff.path.stem + s.name, spectrum_notes, self.SOURCE, s.affine, tags)
            for key in self.RDB_KEYS:
                if key in rdb and (key not in d.meta or key in self.STATED):
                    d.meta.set(key, rdb[key], rdb.source[key], rdb.fields.get(key))
            datasets.append(d)
        return datasets
