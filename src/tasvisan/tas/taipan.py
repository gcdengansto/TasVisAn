from pathlib import Path
import re
import pandas as pd
import numpy as np

import linecache
import h5py
import matplotlib.pyplot as plt

import inspy as npy
from inspy import TripleAxisSpectr
from inspy.insfit import FitConv, UltraFastFitConv
from lmfit import Parameters, fit_report, minimize

from .validator import TaipanCommandValidator
from ..base import TasData
from ..utils.toolfunc import (AnglesToQhkl, strisfloat, strisint, ni_s2_residual, ni_s2_residual_30p5meV, 
                gaussian_residual, lorentzian_residual, fit_peak, angle2, SqwDemo, PrefDemo, SelFormFactor, PrefPhononDemo)
from ..utils.toolfunc import descend_obj



class Taipan(TasData):
    """Taipan class that extends TasData."""
    
    def __init__(self, expnum, title, sample, user):
        super().__init__("Taipan", expnum, title, sample, user)
        #self.specific_value = specific_value

    def _taipan_data_header_info(self, path):
        """
        Parse a neutron data file and extract header information.
        Args:
            path (str): Path to the data file
        Returns:
            dict: Dictionary containing all extracted parameters
        """
        # Dictionary to store all extracted parameters
        params = {}
        
        # Keep track of last header line and data start line
        last_header_line     = ""
        last_header_line_num = 0
        data_start_line      = 0
        line_count           = 0
        
        # Special handling for arrays
        array_params = ['latticeconstants', 'ubmatrix'] #, 'plane_normal'
        
        with open(path, 'r') as f:
            for line in f:
                line_count += 1
                
                if line.startswith('#'):
                    last_header_line = line
                    last_header_line_num = line_count
                    
                    # Skip the header line that contains column names
                    if line.strip().startswith('# Pt.') or '# Pt.' in line:
                        continue
                    
                    # Process parameter line
                    clean_line = line[1:].strip()
                    
                    # Skip empty lines or lines without '='
                    if not clean_line or '=' not in clean_line:
                        continue
                    
                    # Split by the first occurrence of '='
                    key, value = clean_line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Handle special array parameters
                    if key in array_params:
                        # Split by commas and convert to float
                        value = [float(item) for item in value.split()]
                    
                    # Store in dictionary
                    params[key] = value
                else:
                    # First non-comment line is the start of data
                    data_start_line = line_count
                    break
        
        # Add special information about the file structure
        params['_data_start_line'] = data_start_line
        params['_header_line']     = last_header_line
        params['_header_line_num'] = last_header_line_num

        for _k in ('experiment_number', 'scan', 'latticeconstants', 'def_x'):
            if _k not in params:
                raise ValueError(f"Missing required header parameter: {_k}")

        params['expno']   = params.pop('experiment_number')
        params['scanno']  = params.pop('scan')
        params['lattice'] = params.pop('latticeconstants')
        

        params['scanax1'] = params['def_x']
        if params['scanax1'] == "":
            print("scan axis is empty!, please check.")
        if params['scanax1'] in ['h', 'k', 'l']:
            params['scanax1'] = "q" + params['scanax1']
        elif params['scanax1'] in ['e']:
            params['scanax1'] = "en"

        return params


    def taipan_data_to_pd(self, path='', scanno=None):
        """
        Load a single neutron data file into a pandas DataFrame with metadata in attrs.
        Args:
            path (str): Path to the data file
        Returns:
            pandas.DataFrame: DataFrame containing the data with metadata in attrs
        """
        ppath = Path(path)
        
        if not ppath.is_dir():
            raise ValueError(f"Invalid directory path: {path}")
        
        if scanno is None:
            raise ValueError("Scan number cannot be None")
        
        fileinitial = "TAIPAN_exp" + str(self.expnum) + "_scan"

        filefullname = fileinitial + str(scanno) + ".dat"
        
        #for fileindex, filename in enumerate (scanlist):
        #datastart = 0
        #datalines = 0       
     
        fullfilepath  = ppath / Path(filefullname) 
                
        # Parse header information
        params = self._taipan_data_header_info(fullfilepath)
        #print("just run the _taipan_data_header_info function")
        #print(params)
        # Get file structure information
        data_start_line = params.pop('_data_start_line', 0)
        header_line     = params.pop('_header_line', '')
        header_line_num = params.pop('_header_line_num', 0)
        # Process the header line to extract column names
        if header_line.startswith('#'):
            # Remove the leading # and split by whitespace
            header_line = header_line[1:].strip()
        # Create column names from the header line

        #this is a fix for the concatenated column name issue in the header line
        # Define the replacement names for the known concatenated magnet01 block
        MAGNET01_REPLACEMENT = [
            "mag_he_level",
            "mag_temp_sensor",
            "mag_field_sensor",
            "mag_field_setpoint",
            "mag_psupp_field"
        ]

        def is_concatenated_magnet01(token):
            """Detect a concatenated magnet01 block by loose conditions:
            - 'magnet01' appears more than 4 times in the token
            - the token length is greater than 20
            """
            return token.count("magnet01") > 4 and len(token) > 20   # if the token is too long and has multiple 'magnet01', we consider it concatenated

        taipan_column_names = []

        if not header_line:
            raise ValueError(f"No Taipan column header found in {fullfilepath.name}.")

        #print(f"Header line found: {header_line}")
        raw_columns = [col.strip() for col in header_line.split() if col.strip()]

        # Fix any concatenated magnet01 column name blocks
        for col in raw_columns:
            if is_concatenated_magnet01(col):
                print(f"Bad concatenated headline is detected: {col[0:20]+'...'!r} -> replacing with {MAGNET01_REPLACEMENT}")
                taipan_column_names.extend(MAGNET01_REPLACEMENT)
            else:
                taipan_column_names.append(col)


        # Try to read the data part using pandas
        try:
            # No header line found, use pandas to read with default column names
            df = pd.read_csv(fullfilepath, sep=r'\s+', header=None, comment='#')

            seen={}
            unique_taipan_column_names =[]

            for name in taipan_column_names:
                if name not in seen:
                    seen[name] = 1
                    unique_taipan_column_names.append(name)
                else:
                    seen[name] += 1
                    unique_taipan_column_names.append(f"{name}_dup")
            #print(seen)
            df.columns = unique_taipan_column_names
            #print(df.columns)

            if 'qh' in df.columns and 'h' in df.columns:
                df.drop(columns ='qh', inplace=True)
                unique_taipan_column_names.remove('qh')
            if 'qk' in df.columns and 'k' in df.columns:
                df.drop(columns ='qk', inplace=True)
                unique_taipan_column_names.remove('qk')
            if 'ql' in df.columns and 'l' in df.columns:
                df.drop(columns ='ql', inplace=True)
                unique_taipan_column_names.remove('ql')
            if 'en' in df.columns and 'e' in df.columns:
                df.drop(columns ='en', inplace=True)
                unique_taipan_column_names.remove('en')
            
            replace_map = {'h': 'qh', 'k': 'qk', 'l': 'ql', 'e': 'en'}
            temperature_column_map = {
                'Sensor1': 'tempVTI',
                'Sensor2': 'tempSAMP',
                'Sensor3': 'tempSAMP_h1',
                'Sensor4': 'tempSAMP_h2',
            }
            for sensor_name, standard_name in temperature_column_map.items():
                for sensor_type in ('T1_', 'T2_'):
                    column_name = sensor_type + sensor_name
                    if column_name in taipan_column_names:
                        replace_map[column_name] = standard_name
                        break

            # change into standard column names
            #print(df.columns)
            #print(unique_taipan_column_names)
            std_column_names = [replace_map.get(item, item) for item in unique_taipan_column_names]
            df.columns = std_column_names
            #print(f"DataFrame columns after renaming: {df.columns}")

        except Exception as e:
            print(f"Warning: Error parsing data section. {e}")
            print("A empty DataFrame is returned!")
            # Create an empty DataFrame as last resort
            df = pd.DataFrame()
    
        # Store all metadata in the DataFrame's attrs
        df.attrs = params
        
        return df  


    def taipan_hdf_to_pd(self, path='', scanno=90000):
        """Read a Taipan ``TPN*.nx.hdf`` scan into a DataFrame.

        ``scanno`` may be an integer/string scan number (5 or 6 digits) or
        its filename token (one or two leading zeroes plus six digits).
        """
        directory = Path(path).expanduser()
        if not directory.is_dir():
            raise NotADirectoryError("Taipan HDF directory does not exist: {}".format(directory))

        if isinstance(scanno, (int, np.integer)) and not isinstance(scanno, (bool, np.bool_)):
            scan_token = str(int(scanno))
        elif isinstance(scanno, str):
            scan_token = scanno.strip()
        else:
            raise ValueError("Scan number must be an integer or digit string.")

        if not scan_token.isdigit():
            raise ValueError("Scan number must contain digits only.")
        if len(scan_token) == 5:
            scan_token = "00" + scan_token
        elif len(scan_token) == 6:
            scan_token = "0" + scan_token
        elif not (
            (len(scan_token) == 7 and scan_token.startswith("0"))
            or (len(scan_token) == 8 and scan_token.startswith("00"))
        ):
            raise ValueError(
                "Scan number must be 5 or 6 digits, or a zero-padded 7/8-digit HDF token."
            )

        fullpath = directory / "TPN{}{}".format(scan_token, ".nx.hdf")
        if not fullpath.is_file():
            raise FileNotFoundError("Taipan HDF scan file does not exist: {}".format(fullpath))

        columns = {}
        scan_axis = None
        with h5py.File(str(fullpath), "r") as file:
            title_dataset = file.get("/entry1/experiment/title")
            if title_dataset is None:
                raise ValueError("HDF file is missing /entry1/experiment/title: {}".format(fullpath))
            title_values = np.asarray(title_dataset[()]).reshape(-1)
            if not len(title_values):
                title = "no title"
            else:
                title = title_values[0]
                if isinstance(title, (bytes, np.bytes_)):
                    title = title.decode("utf-8", errors="replace")
                elif not isinstance(title, str):
                    title = str(title)

            dataset_paths, column_names = descend_obj(file)
            for dataset_path, column_name in zip(dataset_paths, column_names):
                values = np.asarray(file[dataset_path])
                if "data" in dataset_path:
                    if (
                        values.ndim == 1
                        and len(values) >= 2
                        and np.issubdtype(values.dtype, np.number)
                        and np.abs(values[0] - values[-1]) / (len(values) - 1) > 0.0006
                    ):
                        scan_axis = column_name
                    continue

                if values.ndim != 1:
                    raise ValueError(
                        "Expected one-dimensional HDF data for '{}', got shape {}.".format(
                            dataset_path, values.shape
                        )
                    )
                if column_name in columns:
                    raise ValueError(
                        "HDF file contains more than one dataset for column '{}': {}".format(
                            column_name, fullpath
                        )
                    )
                columns[column_name] = pd.Series(values)

        if not columns:
            raise ValueError("HDF file contains no usable scan columns: {}".format(fullpath))

        data = pd.DataFrame(columns)
        column_renames = {
            "VS_left": "vs_left",
            "VS_right": "vs_right",
            "sensorValueA": "tempVTI",
            "sensorValueB": "tempSAMP",
            "sensorValueC": "tempSAMP_h1",
            "sensorValueD": "tempSAMP_h2",
            "setpoint1": "tempSP1",
            "setpoint2": "tempSP2",
        }
        if "bm1_counts" in data and "bm2_counts" in data:
            column_renames.update({"bm1_counts": "monitor", "bm2_counts": "detector"})
        data.rename(columns=column_renames, inplace=True)
        if data.columns.has_duplicates:
            raise ValueError("HDF column names are not unique after applying Taipan aliases.")

        if scan_axis in data.columns:
            ordered_columns = [scan_axis] + [
                column for column in data.columns if column != scan_axis
            ]
            data = data.reindex(columns=ordered_columns)

        data.attrs = {"scanno": scanno, "scanax1": scan_axis, "title": title}
        return data

    def taipan_hdf_to_dat(self, hdf_path, expnum, output_path=None):
        """Export a Taipan HDF scan as a whitespace-delimited Taipan ``.dat`` file.

        The scan number and moving axes are read from the HDF file. By default,
        the output file is written beside the HDF file; ``output_path`` may
        specify a different output filename.
        """
        hdf_path = Path(hdf_path).expanduser()
        if not hdf_path.is_file():
            raise FileNotFoundError("Taipan HDF scan file does not exist: {}".format(hdf_path))
        if hdf_path.suffixes[-2:] != [".nx", ".hdf"]:
            raise ValueError("Expected a Taipan .nx.hdf file: {}".format(hdf_path))
        if isinstance(expnum, (bool, np.bool_)) or not str(expnum).strip().isdigit():
            raise ValueError("Experiment number must contain digits only.")
        expnum = str(expnum).strip()

        def read_text(file, dataset_path, default=""):
            dataset = file.get(dataset_path)
            if dataset is None:
                return default
            values = np.asarray(dataset[()]).reshape(-1)
            if not len(values):
                return default
            value = values[0]
            if isinstance(value, (bytes, np.bytes_)):
                return value.decode("utf-8", errors="replace").strip()
            return str(value).strip()

        with h5py.File(str(hdf_path), "r") as file:
            internal_filename = read_text(file, "/entry1/experiment/file_name")
            internal_basename = internal_filename.replace("\\", "/").rsplit("/", 1)[-1]
            scan_match = re.fullmatch(r"TPN(0{1,2}\d{6})\.nx\.hdf", internal_basename)
            if scan_match is None:
                raise ValueError(
                    "Could not read a six-digit scan number from the HDF file_name metadata."
                )
            scanno = int(scan_match.group(1)[-6:])

            data_group = file.get("/entry1/data")
            signal = file.get("/entry1/data/data")
            if data_group is None or signal is None:
                raise ValueError("HDF file is missing the /entry1/data scan group.")
            axis_value = signal.attrs.get("axes")
            if axis_value is None:
                raise ValueError("HDF scan data is missing its axes metadata.")
            if isinstance(axis_value, (bytes, np.bytes_)):
                axis_value = axis_value.decode("utf-8", errors="replace")
            if isinstance(axis_value, str):
                axes = [axis for axis in re.split(r"[,;:\s]+", axis_value.strip()) if axis]
            else:
                axes = [
                    item.decode("utf-8", errors="replace").strip()
                    if isinstance(item, (bytes, np.bytes_))
                    else str(item).strip()
                    for item in np.asarray(axis_value).reshape(-1)
                ]
                axes = [axis for axis in axes if axis]
            if not 1 <= len(axes) <= 2 or len(set(axes)) != len(axes):
                raise ValueError("HDF scan must specify one or two distinct moving axes.")

            axis_data = {}
            for axis in axes:
                dataset = data_group.get(axis)
                if dataset is None:
                    target = signal.attrs.get("target", "")
                    if isinstance(target, (bytes, np.bytes_)):
                        target = target.decode("utf-8", errors="replace")
                    target_path = str(target).rsplit("/", 1)[0] + "/" + axis
                    dataset = file.get(target_path)
                if dataset is None or not isinstance(dataset, h5py.Dataset):
                    raise ValueError("HDF file is missing scan-axis data for '{}'.".format(axis))
                values = np.asarray(dataset[()])
                if values.ndim != 1:
                    raise ValueError("HDF scan-axis '{}' must be one-dimensional.".format(axis))
                axis_data[axis] = values

            point_count = len(next(iter(axis_data.values())))
            if point_count == 0 or any(len(values) != point_count for values in axis_data.values()):
                raise ValueError("HDF scan axes have no points or inconsistent lengths.")

            dataset_paths, column_names = descend_obj(file)
            scan_columns = {}
            for dataset_path, column_name in zip(dataset_paths, column_names):
                if column_name in axis_data:
                    continue
                dataset = file[dataset_path]
                values = np.asarray(dataset[()])
                if values.ndim == 1 and len(values) == point_count:
                    scan_columns.setdefault(column_name, values)

            for axis, values in axis_data.items():
                scan_columns[axis] = values

            aliases = {
                "VS_left": "vs_left",
                "VS_right": "vs_right",
                "sensorValueA": "T1_Sensor1",
                "sensorValueB": "T1_Sensor2",
                "sensorValueC": "T1_Sensor3",
                "sensorValueD": "T1_Sensor4",
                "setpoint1": "T1_Setpoint1",
                "setpoint2": "T1_Setpoint2",
                "setpoint3": "T1_Setpoint3",
                "setpoint4": "T1_Setpoint4",
            }
            if "bm1_counts" in scan_columns and "bm2_counts" in scan_columns:
                aliases.update({"bm1_counts": "monitor", "bm2_counts": "detector"})
            renamed = {}
            for name, values in scan_columns.items():
                output_name = aliases.get(name, name)
                if output_name in renamed:
                    raise ValueError(
                        "Multiple HDF datasets map to the .dat column '{}'.".format(
                            output_name
                        )
                    )
                renamed[output_name] = values
            scan_columns = renamed
            for name in ("qh", "qk", "ql", "en"):
                scan_columns.setdefault(name, np.full(point_count, np.nan))
            for name in (
                "T1_Sensor1", "T1_Sensor2", "T1_Sensor3", "T1_Sensor4",
                "T1_Setpoint1", "T1_Setpoint2", "T1_Setpoint3", "T1_Setpoint4",
            ):
                scan_columns.setdefault(name, np.full(point_count, np.nan))

            title = read_text(file, "/entry1/experiment/title", "no title")
            start_time = read_text(file, "/entry1/start_time")
            end_time = read_text(file, "/entry1/end_time")
            sample_name = read_text(file, "/entry1/sample/name")
            sample_description = read_text(file, "/entry1/sample/description")
            proposal = read_text(file, "/entry1/experiment/proposal_id")
            lattice = ["nan"] * 6
            unit_cell = file.get("/entry1/sample/unit_cell")
            if isinstance(unit_cell, h5py.Group):
                unit_cell_values = []
                for key in ("a", "b", "c", "alpha", "beta", "gamma"):
                    value = unit_cell.get(key)
                    if value is None:
                        unit_cell_values = []
                        break
                    unit_cell_values.append(float(np.asarray(value[()]).reshape(-1)[0]))
                if unit_cell_values:
                    lattice = ["{:.6f}".format(value) for value in unit_cell_values]

        preferred_order = (
            "ei", "vei", "ef", "e", "time", "detector",
            "det_err", "monitor", "mcu", "m1", "m1_steps", "m1_counts",
            "ps_right", "ps_left", "ps_top", "ps_bottom", "pa_right", "pa_left",
            "pa_top", "pa_bottom", "m2", "mtilt", "mtrans", "vs_left",
            "vs_right", "s1", "sgl", "sgu", "stl", "stu", "a1", "a2",
            "atrans", "atilt", "ahfocus", "avfocus", "ptsamp", "tfloat", "temp",
            "pghf", "pgvf", "cuhf", "cuvf", "s2",
        )
        data_columns = list(axes)
        data_columns.extend(
            name for name in ("qh", "qk", "ql", "en")
            if name not in data_columns
        )
        data_columns.extend(
            name for name in preferred_order
            if name in scan_columns and name not in data_columns
        )
        data_columns.extend(name for name in scan_columns if name not in data_columns)
        temperature_columns = (
            "T1_Sensor1", "T1_Sensor2", "T1_Sensor3", "T1_Sensor4",
            "T1_Setpoint1", "T1_Setpoint2", "T1_Setpoint3", "T1_Setpoint4",
        )
        data_columns = [
            name for name in data_columns if name not in temperature_columns
        ] + list(temperature_columns)
        if any(len(scan_columns[name]) != point_count for name in data_columns):
            raise ValueError("HDF scan datasets have inconsistent point counts.")

        header = [
            ("raw_file", hdf_path.name),
            ("scan", str(scanno)),
            ("start_time", start_time),
            ("end_time", end_time),
            ("proposal", proposal),
            ("experiment", ""),
            ("experiment_number", expnum),
            ("command", ""),
            ("builtin_command", ""),
            ("users", ""),
            ("local_contact", ""),
            ("scan_title", title),
            ("monochromator", ""),
            ("analyzer", ""),
            ("sense", ""),
            ("collimation", sample_description),
            ("samplename", sample_name),
            ("sampletype", ""),
            ("samplemosaic", ""),
            ("latticeconstants", " ".join(lattice)),
            ("ubmatrix", ""),
            ("mode", ""),
            ("plane_normal", ""),
            ("ubconf", ""),
            ("preset_type", ""),
            ("preset_channel", ""),
            ("preset_value", ""),
            ("def_x", axes[0]),
            ("def_y", axes[1] if len(axes) == 2 else "detector"),
            ("col_headers", ""),
        ]

        if output_path is None:
            output_file = hdf_path.with_name(
                "TAIPAN_exp{}_scan{}.dat".format(expnum, scanno)
            )
        else:
            output_file = Path(output_path).expanduser()
            if output_file.suffix.lower() != ".dat":
                raise ValueError("output_path must have a .dat extension.")
        if not output_file.parent.is_dir():
            raise NotADirectoryError(
                "Output directory does not exist: {}".format(output_file.parent)
            )

        widths = {
            name: max(12, len(name) + 1)
            for name in ["Pt."] + data_columns
        }
        with output_file.open("w", encoding="utf-8", newline="\n") as output:
            for key, value in header:
                output.write("# {} = {}\n".format(key, value))
            output.write("# " + "".join(
                name.rjust(widths[name]) for name in ["Pt."] + data_columns
            ) + "\n")

            for row in range(point_count):
                values = [row + 1]
                values.extend(scan_columns[name][row] for name in data_columns)
                formatted = []
                for name, value in zip(["Pt."] + data_columns, values):
                    if isinstance(value, (int, np.integer)):
                        formatted.append(str(int(value)).rjust(widths[name]))
                    elif isinstance(value, (float, np.floating)):
                        formatted.append("{:.4f}".format(float(value)).rjust(widths[name]))
                    else:
                        formatted.append(str(value).rjust(widths[name]))
                output.write("".join(formatted) + "\n")

        return output_file

    def taipan_scanlist_to_dflist(self, path="", scanlist=None):

        dflist=[]

        if all(isinstance(x, (int, np.integer)) for x in scanlist):
            for scanno in scanlist:
                df  = self.taipan_data_to_pd(path, scanno)
                dflist.append(df)

            #print(f"Totally, {len(dflist)} scans in the list are converted into df. ")
            return dflist   # reduce
        else:
            print("Some element in the list is not integer. sublist in the list is not allowed.")
            return
    
    def taipan_datacombine(self, path="", scanlist=None):
        dflist = self.taipan_scanlist_to_dflist(path, scanlist)
        comb_df=super().tas_datacombine(dflist)
        return comb_df
    
    def taipan_simpleplot(self, path="", scanlist=None, fit=False, initial=None):
        #quick plot without normalization and combination
        dflist = self.taipan_batch_reduction(path, scanlist)
        parlist,fitlist,fig, ax=self.tas_simpleplot(dflist, fit, initial)

        return parlist,fitlist,fig, ax

    def taipan_combplot(self, path='', scanlist=None, fit=False, norm_mon_count = -999999, overplot=False, offset=1000, initial=None ):
        #scanlist can be [123, 125, [130, 132],115]
        dflist=[]
        for scanno in scanlist:
            if isinstance(scanno, list):
                subscanlist = scanno
                subdflist=self.taipan_scanlist_to_dflist(path, subscanlist)
                comb_df=super().tas_datacombine(subdflist)
                #print("datacombined")
                dflist.append(comb_df)
                #print(comb_df)
            if isinstance(scanno, (int, np.integer)):
                single_df = self.taipan_data_to_pd(path, scanno)
                dflist.append(single_df)
        #print(dflist)
        params_df, fitted_df, fig, ax=super().tas_combplot(dflist, fit, norm_mon_count, overplot, offset, initial)

        return params_df, fitted_df, fig, ax

    def taipan_combspline(self, path='', scanlist=None, fit=False, norm_mon_count = -999999, overplot=False, offset=1000, initial=None ):
        #scanlist can be [123, 125, [130, 132],115]
        dflist=[]
        for scanno in scanlist:
            if isinstance(scanno, list):
                subscanlist = scanno
                subdflist=self.taipan_scanlist_to_dflist(path, subscanlist)
                comb_df=super().tas_datacombine(subdflist)
                #print("datacombined")
                dflist.append(comb_df)
                #print(comb_df)
            if isinstance(scanno, (int, np.integer)):
                single_df = self.taipan_data_to_pd(path, scanno)
                dflist.append(single_df)
        #print(dflist)
        params_df, fitted_df, fig, ax=super().tas_combspline(dflist, fit, norm_mon_count, overplot, offset, initial)

        return params_df, fitted_df, fig, ax

    def taipan_batch_reduction(self, path='', scanlist=None, motorlist=None):
        #this function allows scanlist to be [ 2, [3, 4], 5, 6] or [ 12, 23, 34, 45]
        
        dflist     = list()

        for scanno in scanlist:
            #print(f"the problem here:{scanno}")
            #print(isinstance(scanno, int))  # this will be false, int is not np.integer the same
            if isinstance(scanno, (int, np.integer)):
                df = self.taipan_data_to_pd(path, scanno)
            
            elif isinstance(scanno, list):
                subscanlist = scanno
                temp_dflist = self.taipan_scanlist_to_dflist(path, subscanlist)
                df = super().tas_datacombine(temp_dflist)
            else:
                print("Warning: The elements in the list is not int or list.")
                return
            if motorlist:
                col_names = motorlist #['h', 'k', 'l', 'e', 'q',  'm1', 'm2','s1','s2', 'a1', 'a2', 'sgl', 'sgu', 'stu', 'stl', 'sd','dd','i3h','i3v','i4h','i4v','Pt.','i1l','i1r', 'mfh', 'mfv', 'c4s','c4r', 'ei', 'ef', 'count', 'beamMon']
                col_notexist=[]
                for col in col_names:
                    if col not in df.columns:
                        col_notexist.append(col)
                # remove those col_names that is not in the data file in case. 
                col_names= [x for x in col_names if x not in col_notexist] 
                if col_notexist:
                    print(f"Warning: These motors are not in the data:{col_notexist}")

                dflist.append(df[col_names])
            else:
                dflist.append(df)  #fulllist
        return dflist  # reduced to motorlist when given, otherwise the full frames



    def taipan_reduction_by_row(self, path='', scanlist=None, motorlist=None, normalize=False, norm_mon_count = -999999, sortby="tempSAMP"):
        if motorlist is None:
            motorlist = ['qh', 'qk', 'ql', 'en', 'ei','ef', 'm1', 'm2','s1','s2', 'a1', 'a2', 'detector', 'monitor','tempVTI', 'tempSAMP', 'tempSAMP_h1', 'tempSAMP_h2']
        dflist = self.taipan_batch_reduction(path, scanlist, motorlist)
        if normalize:
            dflist=super().tas_datanormalize(dflist, norm_mon_count)
        df_extend = pd.DataFrame(columns=motorlist)

        for df in dflist:
            if df is not None and not df.empty and not df.isna().all().all():
                df_extend = pd.concat([df_extend, df], ignore_index=True)
        if sortby in motorlist:
            df_extend = df_extend.sort_values(by=sortby, ascending = True).reset_index(drop=True)
        return df_extend
    
    def taipan_reduction_anycolumn(self, path='', scanlist=None, motorlist=None, normalize=False, norm_mon_count = -999999, sortby="tempSAMP"):
        if motorlist is None:
            motorlist = ['qh', 'qk', 'ql', 'en', 'ei','ef', 'm1', 'm2','s1','s2', 'a1', 'a2', 'detector', 'monitor','tempVTI', 'tempSAMP', 'tempSAMP_h1', 'tempSAMP_h2']
        dflist = self.taipan_batch_reduction(path, scanlist, motorlist)
        if normalize:
            dflist=super().tas_datanormalize(dflist, norm_mon_count)
        df_extend = pd.DataFrame(columns=motorlist)

        for df in dflist:
            if df is not None and not df.empty and not df.isna().all().all():
                df_extend = pd.concat([df_extend, df], ignore_index=True)
        if sortby in motorlist:
            df_extend = df_extend.sort_values(by=sortby, ascending = True).reset_index(drop=True)
        return df_extend


    def taipan_random_contour(self, path='', scanlist=None, motorlist=None, x_col="qh", y_col="en", xlabel='qh [rlu]', ylabel='en [meV]',title=None, vminmax=None, output_file=None):
        df_total = self.taipan_reduction_by_row(path, scanlist, motorlist=motorlist)
        #print(dflist[0])
        xi, yi, zi, ax = super().tas_random_contour(df_total, x_col=x_col, y_col=y_col, xlabel=xlabel, ylabel=ylabel, title=title, vminmax=vminmax, output_file=output_file)
        return xi, yi, zi, ax


    def taipan_tidy_contour(self, path='', scanlist=None, motorlist=None, x_col='qh', y_col='en', xlabel='Q [rlu]',ylabel='E [meV]', vminmax=None, bRot=False, ax=None):
       
        dflist = self.taipan_batch_reduction(path, scanlist, motorlist=motorlist)
        xx, yy, intt, ax = super().tas_tidy_contour(dflist,  x_col=x_col, y_col=y_col, xlabel=xlabel, ylabel=ylabel, vminmax=vminmax, bRot=bRot, ax=ax)
        return xx, yy, intt, ax


    def taipan_export_hklw(self, path='', scanlist = None, hklw_file=""):
        #single-scan export: scanlist must be a flat list of scan numbers,
        #no nested sublists (taipan_scanlist_to_dflist rejects those).
        #scanlist could be [ 12, 23, 34, 45]

        #print(f"Exporting hklw data for scanlist: {scanlist}")
        #dflist = self.taipan_batch_reduction(path, scanlist, motorlist=['qh', 'qk', 'ql', 'en', 'detector'])
        #print(f"Totally, {len(dflist)} scans in the list are converted into df. ")
        #hklw_df = pd.concat(dflist, ignore_index=True).sort_values(by=dflist[0].attrs['scanax1'],ignore_index=True).reset_index(drop=True) # use the first df scaning axis as the sorting axis, which is usually the case for the same scan type.

        #tas_export_hklw combines the scans itself, so the frames are passed
        #through raw rather than pre-combined here.
        dflist = self.taipan_scanlist_to_dflist(path, scanlist)
        hklw=super().tas_export_hklw(dflist, hklw_file)

        return hklw

    def taipan_batchexport_hklw(self, path='', scanlist = None):
        #this is advanced export function, which can combine data and then export
        #scanlist could be [ 2, [3, 4], 5, 6] or [ 12, 23, 34, 45]
        dflist = self.taipan_batch_reduction(path, scanlist)
        hklw_list = super().tas_batchexport_hklw(dflist)

        return hklw_list


    def taipan_3hepolar_singlecell_decay_fit(self, path='', scanlist_decay = None, tstamp_decay=None, scan_empty=None,  initial_guess = [0.75, 72]):
        if not isinstance(scanlist_decay, list) or not isinstance(tstamp_decay, list) or scan_empty is None:
            raise TypeError("scanlist_decay and tstamp_decay must be lists and scan_empty must be a scan number.")

        dflist_decay = self.taipan_batch_reduction(path, scanlist_decay)
        df_empty     = self.taipan_batch_reduction(path, [scan_empty])[0]   #this is df, not a list
        singlecell_par=super().tas_3hepolar_singlecell_decay_fit(dflist_decay, tstamp_decay, df_empty, initial_guess)

        return singlecell_par
    
    def taipan_3hepolar_nuclearpeaks_correction(self, path='', scanlist_nuclear=None, ts_list=None, polarizer_par=None, analyzer_par=None):
        if not isinstance(scanlist_nuclear, list) or not isinstance(ts_list, list) or not isinstance(polarizer_par, dict) or not isinstance(analyzer_par, dict):
            raise TypeError("scanlist_nuclear and ts_list must be lists and polarizer_par and analyzer_par must be dictionaries")
        dflist_nuclear = self.taipan_batch_reduction(path, scanlist_nuclear)
        params_df = super().tas_3hepolar_nuclearpeaks_correction(dflist_nuclear, ts_list, polarizer_par, analyzer_par)

        return params_df

    def taipan_3hepolar_magneticpeaks_correction(self, path='', scanlist_mag = None, ts_list=None, polarizer_par=None, analyzer_par=None):
        if not isinstance(scanlist_mag, list) or not isinstance(ts_list, list) or not isinstance(polarizer_par, dict) or not isinstance(analyzer_par, dict):
            raise TypeError("scanlist_mag and ts_list must be lists and polarizer_par and analyzer_par must be dictionaries")
        dflist_mag = self.taipan_batch_reduction(path, scanlist_mag)
        params_df = super().tas_3hepolar_magneticpeaks_correction(dflist_mag, ts_list, polarizer_par, analyzer_par)
        
        return params_df


    def taipan_3hepolar_mag_nuclear_mix_correction(self, path='', scan_mag=None, scan_nuclear=None, tstamp = 1.0, polarizer_par=None, analyzer_par=None):
        if scan_mag is None or scan_nuclear is None or not isinstance(polarizer_par, dict) or not isinstance(analyzer_par, dict):
            raise TypeError("scan_mag and scan_nuclear must be scan numbers and polarizer_par and analyzer_par must be dictionaries.")
        dflist     = self.taipan_batch_reduction(path, [scan_mag, scan_nuclear])
        df_mag     = dflist[0]
        df_nuclear = dflist[1]
        I_mag_true = super().tas_3hepolar_mag_nuclear_mix_correction(df_mag, df_nuclear, tstamp, polarizer_par, analyzer_par)
        
        return I_mag_true


    def export_scantitle(self, path='', datafrom_to=None, outputfile=None):
        
        ppath=Path(path)

        if not ppath.is_dir():
            print("Error: wrong path!")
            return

        if datafrom_to is None:
            print("Error: No data from and to number is given")
            return
        if outputfile is None:
            outputfile = "TAIPAN_exp" + self.expnum + "_scanlist.html"

        fileext = ".dat"
        firstno = int(datafrom_to[0])
        lastno  = int(datafrom_to[1])

        filenolist = np.linspace(firstno, lastno, (lastno-firstno+1))

        #print(filenolist)
        scanno_list    = []
        command_list   = []
        scantitle_list = []
        fileinitial    =  "TAIPAN_exp" + self.expnum + "_scan"

        for fileindex, fileno in enumerate (filenolist):

            fullfilename = fileinitial + str(int(fileno)) + fileext

            fullpath= ppath / Path(fullfilename)

            scanno_list.append(int(fileno))
            try:
                with fullpath.open() as f:
                    totallines=list(f)                              #read the lines in the file f, initialize a list
                    for index, line in enumerate (totallines):

                        if (line.find("# command =") != -1):  
                            command_list.append(line[11:-1])
                            #print(command_list)
                            #print(index)
                        if (line.find("# scan_title =")!= -1):
                            scantitle_list.append(line[14:-1])
            except IOError as e:
                print("Couldn't open file (%s)." % e)
                
                
        scan_dict = {"scanno": scanno_list, "command": command_list, "scantitle": scantitle_list}
        
        scanlist  = pd.DataFrame(scan_dict)
        scanlist.to_html( ppath / Path(outputfile))
        #print(scanlist)

        return scanlist


    def export_scanlog(self, path='', logfile=None, outputfile=None):
    
        ppath=Path(path)

        if not ppath.is_dir():
            print("Error: wrong path!")
            return
        if logfile is None:
            print("Error: No logfile name is given")
            return
        if outputfile is None:
            outputfile =  "TAIPAN_exp" + self.expnum + "_scanlist.html"

        fullfilepath = Path(path) / Path(logfile)
        #print(fullfilepath)

        #print(filenolist)
        hdf_filelist   = []
        command_list  = []

        total_line_no = 0
        
        try: 
            with fullfilepath.open() as f:
                for i, l in enumerate(f):
                    total_line_no=i
                    
            total_line_no = total_line_no + 1

            cur_line      = total_line_no + 1

            while cur_line > 0 :
                scancmdfound = 0
                cur_line = cur_line-1
                line = linecache.getline(str(fullfilepath), cur_line)
                if (line.find("nx.hdf updated") != -1):
                    hdf_filelist.append( line[22:32])
                    #print(hdf_filelist)
                    #curscanfootprint = line[22: -1]
                    while (cur_line > 0 ) and (scancmdfound==0):
                        cur_line=cur_line -1
                        line =linecache.getline(str(fullfilepath), cur_line)
                        if line.find("Scanvar:") != -1:
                            cur_line = cur_line-1
                            line1 =linecache.getline(str(fullfilepath), cur_line)
                            cur_line = cur_line-1
                            line2 =linecache.getline(str(fullfilepath), cur_line)
                            cur_line = cur_line-1
                            line3 =linecache.getline(str(fullfilepath), cur_line)
                            if line3[22:32].find("runscan") !=-1 or line3[22:32].find("mscan")   !=-1:
                                command_list.append(line3[22:-1])
                            elif line2[22:32].find("runscan") !=-1 or line2[22:32].find("mscan") !=-1:
                                command_list.append(line2[22:-1])
                            elif line1[22:32].find("runscan") !=-1 or line1[22:32].find("mscan") !=-1:
                                command_list.append(line1[22:-1])
                            else:
                                cur_scan = line[22:76]
                                if line1.find("Scanvar:") !=-1:
                                    cur_scan = cur_scan+line1[22:76]
                                if line2.find("Scanvar:") !=-1:
                                    cur_scan = cur_scan+line2[22:76]
                                if line3.find("Scanvar:") !=-1:
                                    cur_scan = cur_scan+line3[22:76]
                                command_list.append(cur_scan)

                            scancmdfound = 1

            #print(len(hdf_filelist))
            #print(len(command_list))
            scan_dict = {"scanhdf_name": hdf_filelist, "command": command_list}
            scanlist  = pd.DataFrame(scan_dict)
            scanlist  = scanlist[::-1]
            scanlist = scanlist.reset_index(drop=True)
            #scanlist.index = df.index.astype(int)
            #scanlist = scanlist.sort_index(ascendingbool = false)
            outputpath = Path(path) / Path(outputfile)
            #print(outputpath) 
            scanlist.to_html( outputpath )

            #print(pd.index)
            #print(scanlist)
            return scanlist
        
        except FileNotFoundError:
            # Handle the case where the file does not exist
            print("Error: The file does not exist. Please check the file path.")
            return 

        except IOError:
            # Handle other I/O-related errors (e.g., file is corrupted)
            print("Error: The file could not be read. It may be corrupted.")
            return

        except Exception as e:
            # Catch any other unforeseen exceptions
            print(f"An unexpected error occurred: {e}")
            return

    def export_scanlist(self, path='', logfile=None, outputfile=None, progress_callback=None):
        #this is the best function to use.

        ppath=Path(path)

        if not ppath.is_dir():
            print("Error: wrong path!")
            return

        if outputfile is None:
            outputfile =  "TAIPAN_exp" + self.expnum + "_scanlist.html"

        scanlist = self.export_scanlog(path=path, logfile=logfile, outputfile=outputfile)
        if scanlist is not None:

            scanno_list    = []
            command_list   = []
            scantitle_list = []

            total_files = len(scanlist)
            for file_index, hdfname in enumerate(scanlist['scanhdf_name']):

                filename = "TAIPAN_exp" + self.expnum + "_scan" + str(int(hdfname[-7:])) + '.dat'
                datafilepath = Path(path)/Path("Datafiles")/Path(filename)
                #print("file exists? {}".format(datafilepath.is_file()))
                scanno_list.append(int(hdfname[-7:]))
                command = ""
                scantitle = ""
                
                if datafilepath.is_file():
                    try:
                        with datafilepath.open() as f:
                            for line in f:
                                if not command and "# command =" in line:
                                    command = line[11:].rstrip("\r\n")
                                if not scantitle and "# scan_title =" in line:
                                    scantitle = line[14:].rstrip("\r\n")
                                if command and scantitle:
                                    break
                    except IOError as e:
                        print("Couldn't open file ({}).".format(e))
                else:
                    print("File ({}) does not exist.".format(hdfname))

                command_list.append(command or "no-file")
                scantitle_list.append(scantitle or "no-file")
                if progress_callback is not None:
                    progress_callback(file_index + 1, total_files)


            scan_dict = {"scan_no": scanno_list, "command_dat": command_list, "scantitle": scantitle_list}
            scantitlelist  = pd.DataFrame(scan_dict)
            #print(scantitlelist)
            fulllist=pd.merge(scanlist, scantitlelist, how='outer', left_index=True, right_index=True,suffixes=('', ''))
            #print(fulllist.columns)
            fulllist=fulllist[['scan_no','command','scantitle']]
            outputpath = Path(path) / Path(outputfile)
            fulllist.to_html(outputpath)

            return fulllist
        else:
            print("ERROR: no information from the logfile.")
            return pd.DataFrame(columns=['scan_no','command','scantitle'])


    def taipan_calibr_6scans(self, path='', scanlist=None):
        # this function is for the 6 ni scans. each scan has only one peak
        niscan_dflist =   self.taipan_batch_reduction(path, scanlist)

        fitted_data =  pd.DataFrame([])
        params_df   =  pd.DataFrame(columns = ['A', 'A_err', 'w','w_err', 'x0', 'x0_err', 'bg', 'bg_err'])
        
        fig, ax     =  plt.subplots(1, 1)

        for ii in range(len(scanlist)):
            col_x_title = niscan_dflist[ii].attrs['scanax1']
            col_y_title = "detector"

            dataX = niscan_dflist[ii][col_x_title].to_numpy()
            dataY = niscan_dflist[ii][col_y_title].to_numpy()

            #dataX = dataX[np.logical_not(np.isnan(dataX))]
            #dataY = dataY[np.logical_not(np.isnan(dataY))]

            cur_fitpar, cur_fitdat= fit_peak(dataX, dataY, func='G')

            plt.plot(dataX, dataY, 'o', cur_fitdat['X'], cur_fitdat['Y_fit'], '-')
            
            params_df     =  pd.concat([params_df, cur_fitpar], axis=0, ignore_index=True)

            fitted_data   =  pd.merge(fitted_data, cur_fitdat, how='outer', left_index=True, right_index=True, suffixes=("", "_"+str(ii)))

        params_df = params_df.sort_values(by = ['x0'], ascending=False)  # reverse order
        ni_peakpos     = params_df['x0'].to_numpy()
        calibr_result = self.calibr_fit_offset(ni_peakpos)
        #print(calibr_result)
        
        return params_df, fitted_data, calibr_result, fig, ax


    def calibr_fit_offset(self, peaks=None):
        #this is the fitting for calibration
        if peaks is None:
            raise ValueError("No peaks for fit.")
        
        d_pg002 =   3.354
        dataX   =   np.array([1, 2, 3, 4, 5, 6])
        dataY   =   peaks.flatten() 
        # [-33.063978, -38.440318,-55.727153, -66.547779, -69.950519, -82.977134]
        fit_params  =  Parameters()
        fit_params.add('s2_offset',    value  =  0.01)
        fit_params.add('wavelen',      value  =  2.345)

        out   = minimize(ni_s2_residual, fit_params, args=(dataX, dataY), method='Levenberg-Marquardt')
        #print(fit_report(out))

        #print("The fitted parameters:")
        #for name, param in out.params.items():
            #print(f'{:10}: {:6.8f} +/- {:6.8f}'.format(name, param.value, param.stderr))
            
        m1 = np.arcsin(out.params['wavelen'].value/2.0/d_pg002)*180/np.pi

        print("\n\nThe current m1, m2 and s2 offset values are:\n m1: {:6.8f} \n m2: {:6.8f} \n s2 offset: {:6.8f}".format(m1, 2*m1, out.params['s2_offset'].value))
        calibr_result={"m1": m1, "m2": 2*m1, "s2_offset": out.params['s2_offset'].value, "wavelen": out.params['wavelen'].value, }
        return calibr_result



    def taipan_expconfig(self, ef=14.87, aa=4, bb=5, cc=6, ang_a=90, ang_b=90, ang_c=90, uu=np.array([1, 0, 0]), vv=np.array([0, 0, 1])):
        taipan_exp = super().tas_expconfig(ef)
        taipan_exp.method   =   1  # 1 for Popovici, 0 for Cooper-Nathans
        taipan_exp.moncor   =   1
        taipan_exp.efixed   =   ef
        taipan_exp.infin    =  -1    #const-Ef
        
        taipan_exp.mono.dir =   1
        taipan_exp.ana.dir  =  -1
        

        #Put the sample information below
        taipan_exp.sample.a     = aa
        taipan_exp.sample.b     = bb
        taipan_exp.sample.c     = cc
        taipan_exp.sample.alpha = ang_a
        taipan_exp.sample.beta  = ang_b
        taipan_exp.sample.gamma = ang_c
        taipan_exp.sample.u     = uu
        taipan_exp.sample.v     = vv

        taipan_exp.arms    =    [202, 196, 179, 65, 106]   
        taipan_exp.orient1 =  uu
        taipan_exp.orient2 =  vv                #need to be updated

        self.exp = taipan_exp

        return taipan_exp



    def taipan_conv_init(self, hklw=None, exp = None,  initial=None, magion= "Mn2", sqw=SqwDemo, pref=PrefDemo):
        # hklw must be a DataFrame with columns qh, qk, ql, en, detector
        if hklw is None:
            raise ValueError("hklw is None.") 
        if exp is None:
            exp = self.taipan_expconfig(ef = 14.87)

        if initial is None:
            raise ValueError("initial is None.")

        [H, K, L, W, Iobs] =  hklw.to_numpy().T  #split into 1D arrays 
        #dIobs   = np.sqrt(Iobs)

        ffactor=SelFormFactor(magion)
        if ffactor is None:
            print("No Form Factor is used.")
        else:
            AA=ffactor["AA"]
            aa=ffactor["aa"]
            BB=ffactor["BB"]
            bb=ffactor["bb"]
            CC=ffactor["CC"]
            cc=ffactor["cc"]
            DD=ffactor["DD"]
            initial = list(initial) + [AA, aa, BB, bb, CC, cc, DD]  #new initial list
            print(f" {magion} Form Factor is used.")
     

        newH=np.linspace(H[0], H[-1], 101)
        newK=np.linspace(K[0], K[-1], 101)
        newL=np.linspace(L[0], L[-1], 101)
        newW=np.linspace(W[0], W[-1], 101)     
        sim_init = exp.ResConv(sqw, pref, nargout=2, hkle=[newH,newK,newL,newW], METHOD='fix', ACCURACY=[5,5], p=initial)
        simHKLW  = np.column_stack([newH,newK,newL,newW,sim_init])

        return simHKLW
    

    def taipan_convfit(self, hklw=None, exp = None,  initial=None, fixlist=[0,0,0,0,0,0,0,0], magion = "none", sqw=SqwDemo, pref=PrefDemo):
        # hklw must be a DataFrame with columns qh, qk, ql, en, detector
        if hklw is None:
            raise ValueError("hklw is None.") 
        if exp is None:
            exp = self.taipan_expconfig(ef = 14.87)

        if initial is None:
            raise ValueError("initial is None.") 

        hklw = hklw.astype(float)
        [H, K, L, W, Iobs] =  hklw.to_numpy().T  #split into columns
        dIobs = np.sqrt(np.maximum(Iobs, 1e-10))
        #load the FF parameters if magion is given
        ffactor=SelFormFactor(magion)
        if ffactor is None:
            print("No Form Factor is used.")
        else:
            AA=ffactor["AA"]
            aa=ffactor["aa"]
            BB=ffactor["BB"]
            bb=ffactor["bb"]
            CC=ffactor["CC"]
            cc=ffactor["cc"]
            DD=ffactor["DD"]
            initial = list(initial) + [AA, aa, BB, bb, CC, cc, DD]
            fixlist = fixlist       + [ 0,  0,  0,  0,  0,  0,  0]
            print(f" {magion} Form Factor is used.")

        fitter = UltraFastFitConv(exp, sqw, pref, [H,K,L,W], Iobs, dIobs)
        result = fitter.fit_ultrafast(param_initial=initial, param_fixed_mask=fixlist,maxfev=200,use_analytical_jacobian=True,early_stopping=True,verbose=True)
        
        final_params = result['params']
        # To produce a smooth fitted curve
        newH=np.linspace(H[0], H[-1], 101)
        newK=np.linspace(K[0], K[-1], 101)
        newL=np.linspace(L[0], L[-1], 101)
        newW=np.linspace(W[0], W[-1], 101)
        final = exp.ResConv(sqw, pref, nargout=2, hkle=[newH,newK,newL,newW], METHOD='fix', ACCURACY=[5,5], p=final_params)
        fittedHKLW=np.column_stack([newH,newK,newL,newW,final])
        
        return result, fittedHKLW


    def taipan_phonon_convfit(self, hklw=None, exp = None,  initial=None, fixlist=[0,0,0,0,0,0,0,0], sqw=SqwDemo, pref=PrefPhononDemo):
        # hklw must be a DataFrame with columns qh, qk, ql, en, detector
        if hklw is None:
            raise ValueError("hklw is None.") 
        if exp is None:
            exp = self.taipan_expconfig(ef = 14.87)

        if not isinstance(initial, (list)):
                raise ValueError("initial is a list.") 

        [H, K, L, W, Iobs] =  hklw.to_numpy().T  #split into columns
        dIobs=np.sqrt(Iobs)

        fitter     =    FitConv(exp,  sqw,  pref,  [H,K,L,W],  Iobs,  dIobs)

        [final_param, dpa, chisqN, sim, CN, PQ, nit, kvg, details] = fitter.fitwithconv(exp, sqw, pref, [H,K,L,W], Iobs, dIobs, param=initial, paramfixed=fixlist)

        parlist = ['en1','en2','ratio', 'w1','w2','int', 'bg', 'temp']
        str_output = "The fitted parameters:\n"

        for index, (iname, ipar, ierr) in enumerate(zip(parlist, final_param, dpa)):
            str_output=str_output+"P{0}( {1} ): {2:6.8f} +/- {3:6.8f}\n".format(index, iname, ipar, ierr)

        print(str_output)

        # to produce a smooth fitted curve
        newH=np.linspace(H[0], H[-1], 101)
        newK=np.linspace(K[0], K[-1], 101)
        newL=np.linspace(L[0], L[-1], 101)
        newW=np.linspace(W[0], W[-1], 101)
        final      = exp.ResConv(sqw, pref, nargout=2, hkle=[newH,newK,newL,newW], METHOD='fix', ACCURACY=[5,5], p=final_param)
        fittedHKLW = np.column_stack([newH,newK,newL,newW,final])
        
        return final_param, fittedHKLW
    

    def taipan_batch_validate_sim(self, batchfile=None, bsim=False, exp=None):
        """
        Reads and validates commands from a file.
        Returns a list of tuples: (line_number, command, is_valid, message)
        """
        if batchfile is None:
            print("please give the batch files!")
            return
        #valid_cmd_list = []

        results = []
        validator = TaipanCommandValidator()
        
        try:
            with open(batchfile, 'r') as file:
                lines = [line.strip() for line in file.readlines()]
                i = 0
                while i < len(lines):
                    line = lines[i]
                    
                    # Skip empty lines
                    if not line:
                        i += 1
                        continue
                    
                    # Handle mscan command
                    if line.startswith('mscan'):
                        is_valid, message = validator.validate_command(line)
                        if is_valid:
                            print(f"Line {i}: {line} \n Validation Passed.\n")
                            results.append((i + 1, line, is_valid, message))
                            i += 1
                            if bsim :
                                if exp is None:
                                    print("No experiment is provided.")
                                else:
                                    simres=self.taipan_scansim(line,exp=exp)
                                    print(simres)
                        else:
                            print("Invalid cmd!")
                    # Handle drive command
                    elif line.startswith('drive'):
                        # Check if next line exists and is a runscan
                        if i + 1 < len(lines) and lines[i + 1].strip().startswith('runscan'):
                            combined_cmd = f"{line}\n{lines[i + 1]}"
                            is_valid, message = validator.validate_command(combined_cmd)
                            if is_valid:
                                print(f"Line {i} and {i+1}: {combined_cmd} \n Validation Passed.\n")
                                #print(combined_cmd+" is validated.")
                                results.append((i + 1, combined_cmd, is_valid, message))
                                if bsim :
                                    if exp is None:
                                        print("No experiment is provided.")
                                    else:
                                        simres=self.taipan_scansim(combined_cmd, exp=exp)
                                        print(simres)
                                i += 2  # Skip both lines
                            else:
                                print(f"Line {i+1}: {lines[i + 1]} \n Validation Failure: Invalid runscan.\n")
                                i += 1

                        else:
                            # Handle single drive command
                            is_valid, message = validator.validate_command(line)
                            results.append((i + 1, line, is_valid, message))
                            i += 1
                            #print("This is a single drive cmd.")
                            print(f"Line {i}: {line} \n This is a single drive cmd.\n")
                    
                    else:
                        # Invalid command type
                        results.append((i + 1, line, False, "Invalid scan command"))
                        print(f"Line {i+1}: {line} \n Validation False. Invalid scan command.\n")
                        i += 1
                        
        except FileNotFoundError:
            return [(0, "", False, f"File not found: {batchfile}")]
        except Exception as e:
            return [(0, "", False, f"Error reading file: {str(e)}")]
        
        return results


    def taipan_batch_validate(self, batchfile=None):
        # Now read and process the file
        if batchfile is None:
            print("please give the batch files!")
            return
        valid_cmd_list = []
        validation_result = ""
        validator = TaipanCommandValidator()
        try:
            with open(batchfile, 'r') as file:
                lines = file.readlines()
                
            # Process lines
            i = 0
            while i < len(lines):
                # Skip empty or whitespace-only lines
                if not lines[i].strip():
                    i += 1
                    continue
                    
                current_line = lines[i].strip()
                print(f"\nProcessing line {i + 1}:")
                validation_result = validation_result+ f"\nLine {i + 1}:\n"
                #print(f"Content: {current_line}")
                
                if current_line.startswith('mscan'):
                    # Process mscan command
                    valid, message = validator.validate_command(current_line)
                    #print(f"Command type: mscan")
                    #print(f"Valid: {valid}")
                    #print(f"Message: {message}")
                    print(f"Command: {current_line}")
                    
                    
                    if valid:
                        print(f"Validation passed!")
                        validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"Validation passed!\n\n"
                        valid_cmd_list.append(current_line)
                    else: 
                        print(f"Error: mscan error.")
                        validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"Error: mscan error!\n\n"
                    i += 1
                    
                elif current_line.startswith('drive'):
                    # Look ahead for runscan
                    next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
                    
                    if next_line.startswith('runscan'):
                        # Process drive+runscan as a group
                        combined_cmd = f"{current_line}\n{next_line}"
                        valid, message1 = validator.validate_command(combined_cmd)
                        #print(f"Command type: drive+runscan group")
                        #print(f"Message: {message}")
                        print(f"Combined command:\n{combined_cmd}")
                        
                        if valid:
                            print(f"Validation passed!")
                            validation_result = validation_result + f"Combined command:\n{combined_cmd}" + "\n" + f"Validation passed!\n\n"
                            valid_cmd_list.append(current_line)
                            valid_cmd_list.append(next_line)
                        else: 
                            print(f"Error: combined drive-runscan error!")
                            validation_result = validation_result + f"Combined command:\n{combined_cmd}" + "\n" + f"ERROR:combined drive-runscan error!\n\n"
                        i += 2  # Skip both lines
                    else:
                        # Process single drive command
                        valid, message = validator.validate_command(current_line)
                        #print(f"Command type: drive (single)")
                        #print(f"Message: {message}")
                        print(f"Command: {current_line}")
                        
                        if valid:
                            print(f"Validation passed!")
                            validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"Validation passed!\n\n"
                        else: 
                            print(f"Error: drive command error.")
                            validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"ERROR: drive command error!\n\n"
                        i += 1

                elif current_line.startswith('title'):   
                    valid, message = validator.validate_command(current_line)
                    #print(f"Command type: title")
                    #print(f"Valid: {valid}")
                    #print(f"Message: {message}")
                    print(f"Command: {current_line}")
                    
                    if valid:
                        print(f"Validation passed!")
                        validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"Validation passed!\n\n"
                    else: 
                        print(f"Error: title command error.")
                        validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"Error: title command error!\n\n"

                    i += 1

                else:
                    # Invalid command type
                    print(f"Command: {current_line}")
                    print(f"ERROR: unknow command!")
                    validation_result = validation_result+ f"Command: {current_line}"+"\n"+f"ERROR: unknow command!\n\n"
                    i += 1
                    
        except FileNotFoundError:
            print("Error: Test file not found")
        except Exception as e:
            print(f"Error processing file: {str(e)}")

        return validation_result, valid_cmd_list


    def taipan_scansim(self, cmdline="", exp=None, runscanpos=[2, 0, 0, 0]):
        # example: runscan s1 0 10 21 time 1 /monitor  10000
        pd.set_option('display.expand_frame_repr', False)
        if not cmdline:
            print("no cmd")
            return
        
        if exp is None:
            print("There is no experiment.")
            return

        cmd_lines= cmdline.splitlines()
        cmd_items= cmd_lines[0].split()
        print(cmdline)

        if cmd_items[0] == 'drive':
            #drive qh 0 qk 0 ql 2 en 2 \nrunscan s1 0 10 21 time 1 (or monitor  10000)
            if len(cmd_lines) >= 2:
                sim_result = self.taipan_runscansim(cmd_lines[0],cmd_lines[1], exp)
                #print("sim runscan finished")
                return sim_result
            else:
                print("ERROR: This is only a drive command. No runscan is found")
                return

        elif cmd_items[0] == 'mscan':
            # mscan qh 0 0 qk 0 0 ql 0.9 0.005 en 0 0 21 time monitor 10
            sim_result = self.taipan_mscansim(cmd_lines[0], exp)
            #print("sim finished")
            return sim_result
        else:
            print("ERROR: this is not a scan command.")
            return 
 

    def taipan_mscansim(self, mscanline="", exp = None):
        # example: runscan s1 0 10 21 time 1 /monitor  10000

        if not exp:
            print("There is no experiment.")
            return

        if not mscanline:
            print("no cmd")
            return
        
        motorlist = ['m1', 'm2', 's1', 's2', 'a1', 'a2', 'qh', 'qk', 'ql', 'en']
        df_scanpos = pd.DataFrame([])
        validator = TaipanCommandValidator()
        mscan_valid, message = validator.validate_command(mscanline)
        #print(mscan_valid)
        #print(message)
        if mscan_valid:
            cmd_items= mscanline.split()

            if cmd_items[0] == 'mscan':
                # mscan qh 0 0 qk 0 0 ql 0.9 0.005 en 0 0 21 time monitor 10
                if len(cmd_items) <  7:
                    print('The current command is invalid! Please check it if it follows the form: mscan motor1 start1 step1 motor2 start2 step2 numberofsteps time(or monitor) nnnnn.')
                    return
                
                int_part, dec_part = divmod(len(cmd_items)-4, 3)
                if dec_part > 0.000001:
                    print('The number of the parameters is not correct!')
                    return

                for ii in range(int((len(cmd_items)-4)/3)):
                    if cmd_items[3*ii+1] in motorlist:
                        if not strisfloat(cmd_items[3*ii+2]) or  not strisfloat(cmd_items[3*ii+3]):
                            print("Motor {} start position and stepsize is not correct".format(ii+1))
                            return
                    else:
                        print("The motor {} is not in the list".format(cmd_items[ii+1]))
                        return

                if not strisint(cmd_items[-3]):
                    print("The number of steps must be an integer.")
                    return
                if cmd_items[-2] != 'time' and cmd_items[-2] != 'monitor':
                    print("The scan must count against time or monitor.")
                    return
                #df_scanpos = pd.DataFrame([])
                numstep    = int(cmd_items[-3])
                
                for ii in range(int((len(cmd_items)-4)/3)):
                    start      = float(cmd_items[3*ii+2])
                    stepsize   = float(cmd_items[3*ii+3])
                    temppos    = []
                    for jj in range (numstep+1):
                        temppos.append(start+jj*stepsize)
                    #step= (end-start)/(numstep-1)
                    #temppos=np.arange(start, start+numstep*stepsize, stepsize)
                    #print(temppos)
                    df_scanpos[cmd_items[3*ii+1]] = temppos

                # if it is qh qk ql en scan, print the angles too    
                if  'qh' in df_scanpos and 'qk' in df_scanpos and 'ql' in df_scanpos and 'en' in df_scanpos:
                    hkle = df_scanpos[['qh', 'qk','ql','en']].to_numpy().T
                    [M1, M2, S1, S2, A1, A2, Q] = exp.get_spec_angles(hkle)
                    df_scanpos['m1'] = M1
                    df_scanpos['m2'] = M2
                    df_scanpos['s1'] = S1
                    df_scanpos['s2'] = S2
                    df_scanpos['a1'] = A1
                    df_scanpos['a2'] = A2
            
        #pd.set_option('display.expand_frame_repr', False)
        #print(df_scanpos)
        
        return df_scanpos
    
    def taipan_runscansim(self, driveline=None, scanline=None, exp=None):
        # example: runscan s1 0 10 21 time 1 /monitor  10000
        
        if not exp :
            print("There is no experiment.")
            return

        if not driveline:
            print("no drive cmd")
            return
        if not scanline:
            print("no cmd")
            return

        df_scanpos = pd.DataFrame([])

        motorlist = ['m1', 'm2', 's1', 's2', 'a1', 'a2', 'qh', 'qk', 'ql', 'en']

        validator = TaipanCommandValidator()


        #drive_valid, message_a   = validator.validate_command(driveline)
        runscan_valid, message_b = validator.validate_command(driveline + '\n' + scanline) #pass the double line to the validator


        newcmd = "mscan"

        if runscan_valid:

            drive_items = driveline.split()
            scan_items   = scanline.split()

            try:
                motor_index = drive_items.index(scan_items[1])
                #print(f"{target} found at index {index}.")
                for index, item in enumerate(drive_items):
                    if index % 2 == 1:
                        if index != motor_index:
                            newcmd = newcmd + ' ' + drive_items[index] + ' ' + drive_items[index+1] + ' ' + '0.0'

                        else:
                            startpos = float(scan_items[2])
                            stoppos = float(scan_items[3])
                            stepno = float(scan_items[4])
                            if stepno > 0:
                                stepsize= (stoppos-startpos)/stepno
                                newcmd = newcmd + ' ' + drive_items[index] + ' ' + scan_items[2] + ' {}'.format(stepsize)
                            else: 
                                print("the step number must be an positive integer")
                newcmd = newcmd + ' '  + scan_items[4] +  ' '  + scan_items[5] + ' '  + scan_items[6]
                #print(newcmd)

                sim_result = self.taipan_mscansim(newcmd, exp)
                return sim_result

            except ValueError:
                print(f"The scan axis {scan_items[1]} not found in drive command.")
                return


    def taipan_gen_escans(self, hkl_list=[[0,0,1],[0,0,1.5]], e_range=[[0,5], [0,6]], e_step = 0.1, sample_T=1.5, beammon= 1000000, titleTemplate='ABO3 HH0-00L'):
        #generate batch energy scans at a list of Q positions
        batch_str=''
       
        if len(hkl_list) == len(e_range):

            for index, hkl in enumerate( hkl_list ):
                steps = round((e_range[index][1]- e_range[index][0])/e_step)
                scantitle = 'title \"' + titleTemplate+' Q({}, {}, {}) Escan ({} ~ {}meV) at {} K\"\n'.format(hkl[0],hkl[1], hkl[2], e_range[index][0], e_range[index][1], sample_T)
                drivestr  =  'drive qh {} qk {} ql {} en {}\n'.format(hkl[0],hkl[1], hkl[2], e_range[index][0])
                scanstr   =  'runscan en {} {} {} monitor {} \n\n'.format(e_range[index][0],e_range[index][1], steps, beammon)
                batch_str = batch_str + scantitle +drivestr +scanstr
                print(batch_str)
        else:
            print('error: The numbers of Q and E do not match!')

        return batch_str


    def taipan_gen_qscans(self, startQ=[[0,0,1.1],[0.1,0,1.5]], endQ=[[0,0,1.6],[0.9,0,1.5]], q_step = [[0.00, 0.00, 0.01],[0.01, 0.00, 0.00]], en=2, sample_T=1.5, beammon=1000000, titleTemplate='ABO3 HH0-00L'):
        #generate batch Q scans from the startQ to end Q with q_step size at the energy transfer of en
        batch_str=''
        qNameList=['qh', 'qk', 'ql']

        if len(startQ) == len(endQ):

            for index, hkl in enumerate( startQ ):
                dH = abs(startQ[index][0]  - endQ[index][0])
                dK = abs(startQ[index][1]  - endQ[index][1])
                dL = abs(startQ[index][2]  - endQ[index][2])

                deltaList=[dH, dK, dL]
                #print(deltaList)
                scanQList=[]
                # Axes whose start and end coincide; collected for reference only,
                # the scan generation below is driven solely by scanQList.
                fixQList =[]
                midQ=[(startQ[index][0] + endQ[index][0])/2, (startQ[index][1] + endQ[index][1])/2, (startQ[index][2] + endQ[index][2])/2 ]
                

                for idx, delta in enumerate(deltaList):
                    if delta >= 0.0001:
                        scanQList.append(idx)
                    if delta < 0.0001:
                        fixQList.append(idx)

                if len(scanQList) ==0:
                    print("error: startQ and end Q is the same!")
                elif len(scanQList) ==1:
                    if q_step[index][scanQList[0]]== 0:
                        print("error: step could not be zero!")
                    else:
                        steps = round((endQ[index][scanQList[0]] - startQ[index][scanQList[0]])/q_step[index][scanQList[0]])
                        scantitle = 'title \"' + titleTemplate+' Qscan '+ qNameList[scanQList[0]]
                        scantitle = scantitle + '({}~{}) around '.format(startQ[index][scanQList[0]],endQ[index][scanQList[0]])
                        scantitle = scantitle + 'Q({}, {}, {}) at E = {}meV, {}K\"\n'.format(midQ[0], midQ[1], midQ[2], en, sample_T)
                        drivestr  = 'drive qh  {}  qk  {}  ql  {}  en  {}\n'.format(startQ[index][0],startQ[index][1], startQ[index][2], en)
                        scanstr   = 'runscan ' + qNameList[scanQList[0]] + '  {}  {}  {}  monitor  {}\n\n'.format(startQ[index][scanQList[0]], endQ[index][scanQList[0]], steps, beammon)
                        batch_str = batch_str  + scantitle + drivestr + scanstr
                        print(batch_str)

                elif len(scanQList) ==2 or len(scanQList) ==3:
                    #when we scan two or three axes of HKL, use mscan
                    if q_step[index][0]== 0 and q_step[index][1]== 0 and q_step[index][2]== 0 :
                        print("error: at least one step could not be zero!")
                    else:
                        if any(q_step[index][_a] == 0 for _a in scanQList):
                            print("error: step could not be zero for a scanned axis!")
                            continue
                        # All scanned axes in one mscan share the same step count.
                        # steps below is N (the number of intervals); the mscan
                        # step token is N, which yields N+1 points with
                        # stepsize=(end-start)/N.
                        steps_list = [round((endQ[index][_a] - startQ[index][_a])/q_step[index][_a]) for _a in scanQList]
                        if len(set(steps_list)) != 1:
                            print("error: the scanned axes require different step numbers; cannot combine into one mscan!")
                            continue
                        steps = steps_list[0]
                        scantitle = 'title \"' + titleTemplate+' Qscan '+ qNameList[scanQList[0]]
                        scantitle = scantitle + '({}~{}) around '.format(startQ[index][scanQList[0]],endQ[index][scanQList[0]])
                        scantitle = scantitle + 'Q({}, {}, {}) at E = {}meV, {}K\"\n'.format(midQ[0], midQ[1], midQ[2], en, sample_T)
                        #drivestr  = 'drive qh {} qk {} ql {} en {}\n'.format(startQ[index][0],startQ[index][1], startQ[index][2], en)
                        scanstr   = 'mscan qh  {}  {}  '.format(startQ[index][0], q_step[index][0])
                        scanstr   = scanstr + 'qk  {}  {}  '.format(startQ[index][1], q_step[index][1])
                        scanstr   = scanstr + 'ql  {}  {}  '.format(startQ[index][2], q_step[index][2])
                        scanstr   = scanstr + 'en  {}  {}  {}  monitor  {}\n\n'.format(en, 0, steps, beammon)
                        batch_str = batch_str  + scantitle  + scanstr
                        print(batch_str)


        return batch_str