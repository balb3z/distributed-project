
import json
import platform
import psutil
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def get_package_version(package_name):

    try:
        return version(package_name)

    except PackageNotFoundError:
        return "Not installed"


def collect_machine_info():

    cpu_info = {
        "cpu_model": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True)
    }

    ram = psutil.virtual_memory()

    info = {
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu": cpu_info,
        "memory": {
            "total_bytes": ram.total,
            "total_gb": round(
                ram.total / (1024 ** 3), 2
            )
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation()
        },
        "libraries": {
            "numpy": get_package_version("numpy"),
            "pandas": get_package_version("pandas"),
            "psutil": get_package_version("psutil"),
            "dask": get_package_version("dask"),
            "distributed": get_package_version("distributed")
        }
    }

    return info


def save_machine_info(
    filename="machine_info.json"
):

    info = collect_machine_info()

    path = Path(filename)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            info,
            file,
            indent=4,
            ensure_ascii=False
        )

    return info


if __name__ == "__main__":

    info = save_machine_info()

    print("Machine information saved successfully!")

    print(json.dumps(
        info,
        indent=4,
        ensure_ascii=False
    ))
