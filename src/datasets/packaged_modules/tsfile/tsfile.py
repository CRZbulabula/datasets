from dataclasses import dataclass
from typing import Optional, Union

import pyarrow as pa

import datasets
from datasets.builder import Key
from datasets.features.features import Value, Features
from datasets.table import table_cast


logger = datasets.utils.logging.get_logger(__name__)

EXTENSIONS = [".tsfile"]


@dataclass
class TsfileConfig(datasets.BuilderConfig):
    """BuilderConfig for TsFile.

    TsFile is an IoT-native time series file format optimized for storing
    and querying time series data.

    Args:
        batch_size (`int`, *optional*):
            Size of the batches to iterate on when reading data.
        features (`Features`, *optional*):
            Cast the data to `features`.
        start_time (`int` or `str`, *optional*):
            Start timestamp for filtering data. Can be Unix timestamp (int) or ISO format string.
        end_time (`int` or `str`, *optional*):
            End timestamp for filtering data. Can be Unix timestamp (int) or ISO format string.
        device_filter (`list[str]`, *optional*):
            List of device IDs to filter. If None, all devices are included.
        sensor_filter (`list[str]`, *optional*):
            List of sensor IDs to filter. If None, all sensors are included.
        mode (`str`, defaults to "flat"):
            Output mode for the data. Can be "flat" or "device".
            - "flat": Each row is a single data point (timestamp, device, sensor, value)
            - "device": Each row contains all sensors for a device at a timestamp
    """

    batch_size: Optional[int] = None
    features: Optional[datasets.Features] = None
    start_time: Optional[Union[int, str]] = None
    end_time: Optional[Union[int, str]] = None
    device_filter: Optional[list[str]] = None
    sensor_filter: Optional[list[str]] = None
    mode: str = "flat"  # "flat" or "device"

    def __post_init__(self):
        super().__post_init__()
        if self.mode not in ("flat", "device"):
            raise ValueError(f"mode must be 'flat' or 'device', got {self.mode}")


class Tsfile(datasets.ArrowBasedBuilder):
    """ArrowBasedBuilder for TsFile time series format."""

    BUILDER_CONFIG_CLASS = TsfileConfig

    def _info(self):
        return datasets.DatasetInfo(features=self.config.features)

    def _split_generators(self, dl_manager):
        """We handle string, list and dicts in datafiles"""
        if not self.config.data_files:
            raise ValueError(f"At least one data file must be specified, but got data_files={self.config.data_files}")

        try:
            import tsfile
        except ImportError:
            raise ImportError(
                "To load TsFile data, you need to install the tsfile package.\n"
                "You can do this with: pip install datasets[tsfile] or pip install tsfile"
            )

        dl_manager.download_config.extract_on_the_fly = True
        data_files = dl_manager.download(self.config.data_files)
        splits = []

        for split_name, files in data_files.items():
            # Infer features from first file if not provided
            if self.info.features is None:
                for file in files:
                    try:
                        self.info.features = self._infer_features(file)
                        break
                    except Exception as e:
                        logger.warning(f"Failed to infer features from '{file}': {e}")

            splits.append(
                datasets.SplitGenerator(
                    name=split_name,
                    gen_kwargs={"files": files},
                )
            )

        return splits

    def _get_device_sensor_list(self, file_path: str) -> dict[str, list[str]]:
        """Get dictionary of devices and their sensors from a TsFile."""
        import tsfile

        reader = tsfile.TsFileReader(file_path)
        try:
            schemas = reader.get_all_timeseries_schemas()
            device_sensors = {}
            # schemas is a dict: {device_name: DeviceSchema, ...}
            for device_name, device_schema in schemas.items():
                sensors = []
                for ts_schema in device_schema.get_timeseries_list():
                    sensors.append(ts_schema.get_timeseries_name())
                device_sensors[device_name] = sensors
            return device_sensors
        finally:
            reader.close()

    def _get_sensor_dtype(self, file_path: str, device: str, sensor: str):
        """Get the data type of a sensor."""
        import tsfile

        reader = tsfile.TsFileReader(file_path)
        try:
            schemas = reader.get_all_timeseries_schemas()
            # schemas is a dict: {device_name: DeviceSchema, ...}
            if device in schemas:
                device_schema = schemas[device]
                for ts_schema in device_schema.get_timeseries_list():
                    if ts_schema.get_timeseries_name() == sensor:
                        return ts_schema.get_data_type()
            return tsfile.TSDataType.FLOAT
        finally:
            reader.close()

    def _tsdatatype_to_value_type(self, dtype) -> str:
        """Convert TSDataType to datasets Value type."""
        import tsfile

        dtype_map = {
            tsfile.TSDataType.INT32: "int32",
            tsfile.TSDataType.INT64: "int64",
            tsfile.TSDataType.FLOAT: "float32",
            tsfile.TSDataType.DOUBLE: "float64",
            tsfile.TSDataType.BOOLEAN: "bool",
            tsfile.TSDataType.TEXT: "string",
            tsfile.TSDataType.STRING: "string",
            tsfile.TSDataType.BLOB: "string",
            tsfile.TSDataType.DATE: "timestamp[ns]",
            tsfile.TSDataType.TIMESTAMP: "timestamp[ns]",
        }
        return dtype_map.get(dtype, "float64")

    def _infer_features(self, file_path: str) -> Features:
        """Infer features from a TsFile by reading its schema."""
        import tsfile

        try:
            device_sensors = self._get_device_sensor_list(file_path)

            if not device_sensors:
                # Empty file, return default flat mode features
                return Features({
                    "timestamp": Value("int64"),
                    "device": Value("string"),
                    "sensor": Value("string"),
                    "value": Value("float64"),
                })

            if self.config.mode == "flat":
                # In flat mode, we infer value type from the first sensor
                first_device = list(device_sensors.keys())[0]
                first_sensor = device_sensors[first_device][0] if device_sensors[first_device] else None

                if first_sensor:
                    dtype = self._get_sensor_dtype(file_path, first_device, first_sensor)
                    value_type = self._tsdatatype_to_value_type(dtype)
                else:
                    value_type = "float64"

                return Features({
                    "timestamp": Value("int64"),
                    "device": Value("string"),
                    "sensor": Value("string"),
                    "value": Value(value_type),
                })
            else:  # device mode
                features = {"timestamp": Value("int64"), "device": Value("string")}

                for device, sensors in device_sensors.items():
                    for sensor in sensors:
                        if self.config.sensor_filter is None or sensor in self.config.sensor_filter:
                            dtype = self._get_sensor_dtype(file_path, device, sensor)
                            value_type = self._tsdatatype_to_value_type(dtype)
                            features[sensor] = Value(value_type)

                return Features(features)

        except Exception as e:
            logger.warning(f"Error inferring features: {e}, using default features")
            return Features({
                "timestamp": Value("int64"),
                "device": Value("string"),
                "sensor": Value("string"),
                "value": Value("float64"),
            })

    def _cast_table(self, pa_table: pa.Table) -> pa.Table:
        if self.info.features is not None:
            pa_table = table_cast(pa_table, self.info.features.arrow_schema)
        return pa_table

    def _generate_shards(self, files):
        yield from files

    def _generate_tables(self, files):
        import tsfile

        batch_size = self.config.batch_size or 10000

        for file_idx, file in enumerate(files):
            try:
                device_sensors = self._get_device_sensor_list(file)

                # Apply device filter
                if self.config.device_filter:
                    device_sensors = {d: s for d, s in device_sensors.items() if d in self.config.device_filter}

                if not device_sensors:
                    logger.warning(f"No devices found in file '{file}' after filtering")
                    continue

                # Get time range
                start_time = self._parse_time(self.config.start_time)
                end_time = self._parse_time(self.config.end_time)

                if self.config.mode == "flat":
                    yield from self._generate_tables_flat(
                        file, device_sensors, start_time, end_time, file_idx, batch_size
                    )
                else:  # device mode
                    yield from self._generate_tables_device(
                        file, device_sensors, start_time, end_time, file_idx, batch_size
                    )

            except Exception as e:
                logger.error(f"Failed to read file '{file}' with error {type(e).__name__}: {e}")
                raise

    def _generate_tables_flat(self, file_path: str, device_sensors: dict, start_time, end_time, file_idx, batch_size):
        """Generate tables in flat mode - each row is a single data point."""
        import tsfile

        batch_data = []
        batch_idx = 0

        reader = tsfile.TsFileReader(file_path)
        try:
            for device, sensors in device_sensors.items():
                # Apply sensor filter
                if self.config.sensor_filter:
                    sensors = [s for s in sensors if s in self.config.sensor_filter]

                if not sensors:
                    continue

                try:
                    # Query data for this device and its sensors
                    result_set = reader.query_timeseries(
                        device_name=device,
                        sensor_list=sensors,
                        start_time=start_time if start_time is not None else 0,
                        end_time=end_time if end_time is not None else 9223372036854775807
                    )

                    # Get column info to map indices
                    col_info = result_set.get_result_column_info()
                    col_names = list(col_info.keys())

                    # Iterate through results
                    row_count = 0
                    while result_set.next():
                        # First column is always time
                        timestamp = result_set.get_value_by_index(1)

                        # Remaining columns are sensors
                        for i, col_name in enumerate(col_names[1:], start=2):
                            # col_name format: device.sensor
                            sensor_name = col_name.split(".", 1)[1] if "." in col_name else col_name
                            value = result_set.get_value_by_index(i)

                            batch_data.append({
                                "timestamp": int(timestamp),
                                "device": device,
                                "sensor": sensor_name,
                                "value": value,
                            })

                            if len(batch_data) >= batch_size:
                                pa_table = self._create_table_from_batch(batch_data)
                                yield Key(file_idx, batch_idx), self._cast_table(pa_table)
                                batch_data = []
                                batch_idx += 1

                        row_count += 1

                    result_set.close()

                except Exception as e:
                    logger.warning(f"Error reading device '{device}': {e}")
                    continue

        finally:
            reader.close()

        # Yield remaining data
        if batch_data:
            pa_table = self._create_table_from_batch(batch_data)
            yield Key(file_idx, batch_idx), self._cast_table(pa_table)

    def _generate_tables_device(self, file_path: str, device_sensors: dict, start_time, end_time, file_idx, batch_size):
        """Generate tables in device mode - each row has all sensors for a device."""
        import tsfile
        from collections import defaultdict

        # Collect all data first, then group by timestamp and device
        all_data = defaultdict(lambda: defaultdict(dict))  # device -> timestamp -> {sensor: value}
        all_sensors = set()

        reader = tsfile.TsFileReader(file_path)
        try:
            for device, sensors in device_sensors.items():
                # Apply sensor filter
                if self.config.sensor_filter:
                    sensors = [s for s in sensors if s in self.config.sensor_filter]

                if not sensors:
                    continue

                try:
                    result_set = reader.query_timeseries(
                        device_name=device,
                        sensor_list=sensors,
                        start_time=start_time if start_time is not None else 0,
                        end_time=end_time if end_time is not None else 9223372036854775807
                    )

                    # Get column info to map indices
                    col_info = result_set.get_result_column_info()
                    col_names = list(col_info.keys())

                    # Iterate through results
                    while result_set.next():
                        timestamp = int(result_set.get_value_by_index(1))

                        # Remaining columns are sensors
                        for i, col_name in enumerate(col_names[1:], start=2):
                            sensor_name = col_name.split(".", 1)[1] if "." in col_name else col_name
                            value = result_set.get_value_by_index(i)
                            all_sensors.add(sensor_name)
                            all_data[device][timestamp][sensor_name] = value

                    result_set.close()

                except Exception as e:
                    logger.warning(f"Error reading device '{device}': {e}")
                    continue

        finally:
            reader.close()

        # Convert to batches
        batch_data = []
        batch_idx = 0

        for device, timestamps in all_data.items():
            for timestamp, sensor_values in timestamps.items():
                row = {
                    "timestamp": timestamp,
                    "device": device,
                }
                # Add all sensor values (use None for missing sensors)
                for sensor in all_sensors:
                    row[sensor] = sensor_values.get(sensor, None)
                batch_data.append(row)

                if len(batch_data) >= batch_size:
                    pa_table = self._create_table_from_batch(batch_data)
                    yield Key(file_idx, batch_idx), self._cast_table(pa_table)
                    batch_data = []
                    batch_idx += 1

        # Yield remaining data
        if batch_data:
            pa_table = self._create_table_from_batch(batch_data)
            yield Key(file_idx, batch_idx), self._cast_table(pa_table)

    def _create_table_from_batch(self, batch_data: list) -> pa.Table:
        """Create a PyArrow table from batch data."""
        if not batch_data:
            return pa.table({})

        # Convert list of dicts to dict of lists
        columns = {key: [row.get(key) for row in batch_data] for key in batch_data[0].keys()}
        return pa.table(columns)

    def _parse_time(self, time_val: Optional[Union[int, str]]) -> Optional[int]:
        """Parse time value to Unix timestamp in milliseconds."""
        if time_val is None:
            return None

        if isinstance(time_val, int):
            return time_val

        if isinstance(time_val, str):
            # Try parsing ISO format
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(time_val.replace('Z', '+00:00'))
                return int(dt.timestamp() * 1000)
            except ValueError:
                # Try parsing as integer string
                try:
                    return int(time_val)
                except ValueError:
                    logger.warning(f"Could not parse time value: {time_val}")
                    return None

        return None
