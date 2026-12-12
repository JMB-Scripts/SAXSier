import os
import subprocess
import shutil

def get_pymol_path():
    """Return full path to pymol, whether in PATH or as alias in interactive bash"""
    # Try PATH
    pymol_path = shutil.which("pymol")
    if pymol_path:
        return pymol_path

    # Try interactive shell alias
    try:
        result = subprocess.run(
            ['bash', '-i', '-c', 'alias pymol'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if result.returncode == 0 and 'alias pymol=' in result.stdout:
            # Example: alias pymol='/Applications/PyMOL.app/Contents/bin/pymol'
            alias_line = result.stdout.strip().split('=')[1]
            alias_path = alias_line.strip("'\"")
            return alias_path
    except Exception as e:
        print(f"Failed to detect alias: {e}")

    return None


# ========================== Script begins ==========================

print("############################################")
print("Manual:")
print("Create a report of Chi^2 and display models in PyMOL")
print("############################################")
min_model = input("Enter first model number (01, 02, ... 10, 20, ...): ")
max_model = input("Enter last model number: ")
print("###########################")

output_file = f"Dammif-{min_model}-{max_model}-chi2.txt"

# 1- Regroup Chi^2 values
try:
    if os.path.exists(output_file):
        os.remove(output_file)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("file_name chi2_value\n")

    for i in range(int(min_model), int(max_model) + 1):
        model_number = f"{i:02d}"
        for root, _, files in os.walk(model_number):
            for file in files:
                if file.endswith(".fir"):
                    file_path = os.path.join(root, file)
                    file_name = os.path.basename(file_path)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            lines = f.readlines()
                    except UnicodeDecodeError:
                        with open(file_path, "r", encoding="ISO-8859-1") as f:
                            lines = f.readlines()
                    for line in lines:
                        if "Chi^2=" in line:
                            chi2_value = line.split("Chi^2=")[1].strip()
                            with open(output_file, "a", encoding="utf-8") as output:
                                output.write(f"{file_name} {chi2_value}\n")

except Exception as e:
    print(f"An error occurred: {str(e)}")

# 2- PyMOL part
print("###########################")

# Resolve PyMOL command
pymol_cmd = get_pymol_path()
if not pymol_cmd:
    print("Error: PyMOL not found in PATH or as alias.")
else:
    try:
        subprocess.run([pymol_cmd, "--version"], check=True)
    except Exception as e:
        print(f"PyMOL invocation failed: {e}")

    try:
        # Clean old files
        for old_file in ["a.pml", "tmp.txt"]:
            if os.path.exists(old_file):
                os.remove(old_file)

        # Create a.pml for PyMOL display
        with open("a.pml", "w") as f:
            f.write('cmd.hide("everything","all")\n')
            f.write('cmd.show("spheres","all")\n')
            f.write('util.mass_align("01-1",0,_self=cmd)\n')
            f.write('cmd.delete("aln_all_to_01-1")\n\n')

        # Create the PyMOL launch script
        pymol_name = f"pymol-{min_model}-{max_model}.sh"
        with open(pymol_name, "w") as f:
            f.write(f"{pymol_cmd} ")
            for i in range(int(min_model), int(max_model) + 1):
                model_number = f"{i:02d}"
                for root, _, files in os.walk(model_number):
                    for file in files:
                        if file.endswith(".cif"):
                            f.write(os.path.join(root, file) + " ")
            f.write("a.pml\n")

        # Ensure single line and add shebang
        if os.path.exists(pymol_name):
            with open(pymol_name, "r") as f:
                content = f.read().replace("\n", " ")
            content = "#!/bin/sh\n" + content
            with open(pymol_name, "w") as f:
                f.write(content)

        os.chmod(pymol_name, 0o755)

        # Launch PyMOL script
        path_to_script = f"./{pymol_name}"
        subprocess.run(path_to_script, shell=True, check=False)

    except Exception as e:
        print(f"An error occurred: {str(e)}")