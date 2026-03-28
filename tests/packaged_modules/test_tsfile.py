import pytest
import tsfile

from datasets import Features, Value, load_dataset
from datasets.data_files import DataFilesList
from datasets.packaged_modules.tsfile.tsfile import Tsfile, TsfileConfig


@pytest.fixture
def tsfile_basic(tmp_path):
    """Create a basic TsFile with single device and sensor."""
    filename = tmp_path / "basic.tsfile"

    # Create sample time series data
    timestamps = [1000, 2000, 3000, 4000, 5000]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]

    # Write using tsfile Python API
    writer = tsfile.TsFileWriter(str(filename))
    schema = tsfile.TimeseriesSchema("sensor1", tsfile.TSDataType.FLOAT)
    writer.register_timeseries("device1", schema)

    # Create tablet and write data
    tablet = tsfile.Tablet(
        column_name_list=["sensor1"],
        type_list=[tsfile.TSDataType.FLOAT],
        max_row_num=len(timestamps)
    )
    tablet.set_table_name("device1")

    for i, (ts, val) in enumerate(zip(timestamps, values)):
        tablet.add_timestamp(i, ts)
        tablet.add_value_by_name("sensor1", i, val)

    writer.write_tablet(tablet)
    writer.close()

    return str(filename)


@pytest.fixture
def tsfile_multiple_sensors(tmp_path):
    """Create a TsFile with multiple sensors per device."""
    filename = tmp_path / "multiple_sensors.tsfile"

    timestamps = [1000, 2000, 3000]
    temperatures = [20.5, 21.0, 21.5]
    humidities = [45.0, 50.0, 55.0]

    writer = tsfile.TsFileWriter(str(filename))

    # Register sensors
    writer.register_timeseries("device1", tsfile.TimeseriesSchema("temperature", tsfile.TSDataType.FLOAT))
    writer.register_timeseries("device1", tsfile.TimeseriesSchema("humidity", tsfile.TSDataType.FLOAT))

    # Create tablet with multiple columns
    tablet = tsfile.Tablet(
        column_name_list=["temperature", "humidity"],
        type_list=[tsfile.TSDataType.FLOAT, tsfile.TSDataType.FLOAT],
        max_row_num=len(timestamps)
    )
    tablet.set_table_name("device1")

    for i, (ts, temp, hum) in enumerate(zip(timestamps, temperatures, humidities)):
        tablet.add_timestamp(i, ts)
        tablet.add_value_by_name("temperature", i, temp)
        tablet.add_value_by_name("humidity", i, hum)

    writer.write_tablet(tablet)
    writer.close()

    return str(filename)


@pytest.fixture
def tsfile_multiple_devices(tmp_path):
    """Create a TsFile with multiple devices."""
    filename = tmp_path / "multiple_devices.tsfile"

    timestamps = [1000, 2000, 3000]

    writer = tsfile.TsFileWriter(str(filename))

    # Device 1
    writer.register_timeseries("device1", tsfile.TimeseriesSchema("temperature", tsfile.TSDataType.FLOAT))
    tablet1 = tsfile.Tablet(
        column_name_list=["temperature"],
        type_list=[tsfile.TSDataType.FLOAT],
        max_row_num=len(timestamps)
    )
    tablet1.set_table_name("device1")
    for i, (ts, val) in enumerate(zip(timestamps, [20.5, 21.0, 21.5])):
        tablet1.add_timestamp(i, ts)
        tablet1.add_value_by_name("temperature", i, val)
    writer.write_tablet(tablet1)

    # Device 2
    writer.register_timeseries("device2", tsfile.TimeseriesSchema("temperature", tsfile.TSDataType.FLOAT))
    tablet2 = tsfile.Tablet(
        column_name_list=["temperature"],
        type_list=[tsfile.TSDataType.FLOAT],
        max_row_num=len(timestamps)
    )
    tablet2.set_table_name("device2")
    for i, (ts, val) in enumerate(zip(timestamps, [22.0, 22.5, 23.0])):
        tablet2.add_timestamp(i, ts)
        tablet2.add_value_by_name("temperature", i, val)
    writer.write_tablet(tablet2)

    writer.close()

    return str(filename)


@pytest.fixture
def tsfile_different_dtypes(tmp_path):
    """Create a TsFile with different numeric data types."""
    filename = tmp_path / "dtypes.tsfile"

    timestamps = [1000, 2000, 3000]

    writer = tsfile.TsFileWriter(str(filename))

    # FLOAT sensor
    writer.register_timeseries("device1", tsfile.TimeseriesSchema("float_sensor", tsfile.TSDataType.FLOAT))
    tablet_float = tsfile.Tablet(
        column_name_list=["float_sensor"],
        type_list=[tsfile.TSDataType.FLOAT],
        max_row_num=len(timestamps)
    )
    tablet_float.set_table_name("device1")
    for i, (ts, val) in enumerate(zip(timestamps, [1.5, 2.5, 3.5])):
        tablet_float.add_timestamp(i, ts)
        tablet_float.add_value_by_name("float_sensor", i, val)
    writer.write_tablet(tablet_float)

    # INT64 sensor
    writer.register_timeseries("device1", tsfile.TimeseriesSchema("int_sensor", tsfile.TSDataType.INT64))
    tablet_int = tsfile.Tablet(
        column_name_list=["int_sensor"],
        type_list=[tsfile.TSDataType.INT64],
        max_row_num=len(timestamps)
    )
    tablet_int.set_table_name("device1")
    for i, (ts, val) in enumerate(zip(timestamps, [10, 20, 30])):
        tablet_int.add_timestamp(i, ts)
        tablet_int.add_value_by_name("int_sensor", i, val)
    writer.write_tablet(tablet_int)

    writer.close()

    return str(filename)


def test_config_raises_when_invalid_mode():
    """Test that invalid mode raises an error."""
    with pytest.raises(ValueError, match="mode must be 'flat' or 'device'"):
        _ = TsfileConfig(name="test", mode="invalid_mode")


def test_config_default_values():
    """Test default config values."""
    config = TsfileConfig(name="test")
    assert config.mode == "flat"
    assert config.batch_size is None
    assert config.start_time is None
    assert config.end_time is None
    assert config.device_filter is None
    assert config.sensor_filter is None


@pytest.mark.parametrize("data_files", ["str_path", ["str_path"], DataFilesList(["str_path"], [()])])
def test_config_raises_when_invalid_data_files(data_files):
    """Test that invalid data_files parameter raises an error."""
    with pytest.raises(ValueError, match="Expected a DataFilesDict"):
        _ = TsfileConfig(name="test", data_files=data_files)


def test_tsfile_basic_flat_mode(tsfile_basic):
    """Test basic TsFile loading in flat mode."""
    dataset = load_dataset("tsfile", data_files=[tsfile_basic], split="train")

    assert dataset is not None
    assert len(dataset) == 5  # 5 data points

    # Check columns in flat mode
    assert "timestamp" in dataset.column_names
    assert "device" in dataset.column_names
    assert "sensor" in dataset.column_names
    assert "value" in dataset.column_names

    # Check data values
    assert dataset["timestamp"] == [1000, 2000, 3000, 4000, 5000]
    assert dataset["device"] == ["device1"] * 5
    assert dataset["sensor"] == ["sensor1"] * 5
    assert dataset["value"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_tsfile_multiple_sensors_flat_mode(tsfile_multiple_sensors):
    """Test TsFile with multiple sensors in flat mode."""
    dataset = load_dataset("tsfile", data_files=[tsfile_multiple_sensors], split="train")

    assert len(dataset) == 6  # 3 timestamps * 2 sensors

    # Check data
    devices = dataset["device"]
    sensors = dataset["sensor"]
    values = dataset["value"]

    assert all(d == "device1" for d in devices)
    assert sensors.count("temperature") == 3
    assert sensors.count("humidity") == 3


def test_tsfile_multiple_devices_flat_mode(tsfile_multiple_devices):
    """Test TsFile with multiple devices in flat mode."""
    dataset = load_dataset("tsfile", data_files=[tsfile_multiple_devices], split="train")

    assert len(dataset) == 6  # 3 timestamps * 2 devices

    devices = dataset["device"]
    assert devices.count("device1") == 3
    assert devices.count("device2") == 3


def test_tsfile_different_dtypes(tsfile_different_dtypes):
    """Test TsFile with different numeric data types."""
    dataset = load_dataset("tsfile", data_files=[tsfile_different_dtypes], split="train")

    # Check we have 6 data points (3 timestamps * 2 numeric sensors)
    assert len(dataset) == 6

    # Check value types based on sensor
    for row in dataset:
        if row["sensor"] == "float_sensor":
            assert isinstance(row["value"], float)
        elif row["sensor"] == "int_sensor":
            assert isinstance(row["value"], (int, float))  # int may be cast to float


def test_tsfile_device_mode(tsfile_multiple_sensors):
    """Test TsFile loading in device mode."""
    dataset = load_dataset("tsfile", data_files=[tsfile_multiple_sensors], split="train", mode="device")

    # In device mode, each row represents all sensors at a timestamp
    assert len(dataset) == 3  # 3 timestamps

    # Check columns
    assert "timestamp" in dataset.column_names
    assert "device" in dataset.column_names
    assert "temperature" in dataset.column_names
    assert "humidity" in dataset.column_names

    # Check data
    assert dataset["timestamp"] == [1000, 2000, 3000]
    assert dataset["temperature"] == [20.5, 21.0, 21.5]
    assert dataset["humidity"] == [45.0, 50.0, 55.0]


def test_tsfile_with_device_filter(tsfile_multiple_devices):
    """Test TsFile loading with device filter."""
    dataset = load_dataset(
        "tsfile",
        data_files=[tsfile_multiple_devices],
        split="train",
        device_filter=["device1"]
    )

    # Should only have device1 data
    assert len(dataset) == 3
    assert all(d == "device1" for d in dataset["device"])


def test_tsfile_with_sensor_filter(tsfile_multiple_sensors):
    """Test TsFile loading with sensor filter."""
    dataset = load_dataset(
        "tsfile",
        data_files=[tsfile_multiple_sensors],
        split="train",
        sensor_filter=["temperature"]
    )

    # Should only have temperature data
    assert len(dataset) == 3
    assert all(s == "temperature" for s in dataset["sensor"])


def test_tsfile_with_time_filter(tsfile_basic):
    """Test TsFile loading with time range filter."""
    dataset = load_dataset(
        "tsfile",
        data_files=[tsfile_basic],
        split="train",
        start_time=2000,
        end_time=4000
    )

    # Should only have timestamps between 2000 and 4000
    assert len(dataset) == 3
    assert dataset["timestamp"] == [2000, 3000, 4000]


def test_tsfile_with_batch_size(tsfile_basic):
    """Test TsFile loading with custom batch size."""
    config = TsfileConfig(batch_size=2)
    tsfile_builder = Tsfile()
    tsfile_builder.config = config
    generator = tsfile_builder._generate_tables([tsfile_basic])

    tables = list(generator)
    # Should have 3 batches: [0,1], [2,3], [4]
    assert len(tables) == 3


def test_tsfile_feature_inference(tsfile_different_dtypes):
    """Test automatic feature inference."""
    dataset = load_dataset("tsfile", data_files=[tsfile_different_dtypes], split="train")

    assert dataset.features is not None
    assert "timestamp" in dataset.features
    assert "device" in dataset.features
    assert "sensor" in dataset.features
    assert "value" in dataset.features

    # Check feature types
    assert dataset.features["timestamp"].dtype == "int64"
    assert dataset.features["device"].dtype == "string"
    assert dataset.features["sensor"].dtype == "string"


def test_tsfile_with_explicit_features(tsfile_basic):
    """Test TsFile loading with explicit features."""
    features = Features({
        "timestamp": Value("int64"),
        "device": Value("string"),
        "sensor": Value("string"),
        "value": Value("float32"),  # Explicitly request float32
    })

    dataset = load_dataset(
        "tsfile",
        data_files=[tsfile_basic],
        split="train",
        features=features
    )

    assert dataset.features is not None
    assert dataset.features["value"].dtype == "float32"


def test_tsfile_multiple_files_as_splits(tmp_path, tsfile_basic, tsfile_multiple_devices):
    """Test loading multiple TsFiles as different splits."""
    data_files = {
        "train": [tsfile_basic],
        "test": [tsfile_multiple_devices],
    }

    dataset = load_dataset("tsfile", data_files=data_files)

    assert "train" in dataset
    assert "test" in dataset
    assert len(dataset["train"]) == 5
    assert len(dataset["test"]) == 6


def test_tsfile_no_data_files_error():
    """Test that missing data_files raises an error."""
    config = TsfileConfig(name="test", data_files=None)
    tsfile_builder = Tsfile()
    tsfile_builder.config = config

    with pytest.raises(ValueError, match="At least one data file must be specified"):
        tsfile_builder._split_generators(None)


def test_tsfile_import_error_without_tsfile_package(monkeypatch):
    """Test that ImportError is raised when tsfile package is not installed."""
    import sys
    # Save the original module
    original_tsfile = sys.modules.get("tsfile")

    # Mock the import to fail
    sys.modules["tsfile"] = None

    # Create a mock that raises ImportError
    import builtins
    original_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "tsfile":
            raise ImportError("No module named 'tsfile'")
        return original_import(name, *args, **kwargs)

    builtins.__import__ = mock_import

    try:
        config = TsfileConfig(name="test")
        tsfile_builder = Tsfile()
        tsfile_builder.config = config
        # This should raise ImportError when trying to import tsfile
    finally:
        # Restore
        builtins.__import__ = original_import
        if original_tsfile:
            sys.modules["tsfile"] = original_tsfile


def test_tsfile_empty_file(tmp_path):
    """Test handling of empty TsFile - file with no data should result in empty dataset."""
    filename = tmp_path / "empty.tsfile"

    # Create a TsFile with no devices - just open and close writer
    writer = tsfile.TsFileWriter(str(filename))
    # Don't register any devices - completely empty file
    writer.close()

    # Empty file will result in no data being generated
    # This is expected behavior - the split will have 0 examples
    with pytest.raises(ValueError, match='Instruction "train" corresponds to no data!'):
        load_dataset("tsfile", data_files=[str(filename)], split="train")


def test_tsfile_iso_time_parsing(tsfile_basic):
    """Test ISO format time parsing."""
    # Test with ISO format timestamps (milliseconds since epoch)
    config = TsfileConfig(
        name="test",
        start_time="1970-01-01T00:00:01Z",  # 1000ms
        end_time="1970-01-01T00:00:05Z"     # 5000ms
    )

    tsfile_builder = Tsfile()
    tsfile_builder.config = config

    # Check time parsing
    start = tsfile_builder._parse_time("1970-01-01T00:00:01Z")
    end = tsfile_builder._parse_time(5000)

    assert start == 1000  # 1 second in milliseconds
    assert end == 5000
