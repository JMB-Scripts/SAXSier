import os
import subprocess
import shutil
import time

print("############################################")
print("Manual:")
print("It will run Damaver from damaver-xx-yy.sh using the default option")
print("Better to run it through a screen")
print("The script will copy all *-1.cif in one Damaver-XX-YY folder")
print("############################################")

# Step 1 — Detect .out file
files = [filename for filename in os.listdir() if filename.endswith('.out')]
if not files:
    print("No .out file found in the current directory.")
    exit()
elif len(files) > 1:
    print("Multiple .out files found:")
    for i, file in enumerate(files):
        print(f"{i+1}: {file}")
    index = int(input("Select the file number to use: ")) - 1
    GN = files[index]
else:
    GN = files[0]

print(f"Is your P(r) file named {GN} (y/n)")
resp = input()
if resp.lower() == "n":
    print("Give the name of your P(r) file")
    exit()

# Step 2 — Folder selection and symmetry
print("\nEnter first folder number (1, 2... 10... 20...)")
min = int(input())
print("Enter last folder number")
max = int(input())
print("##########################")
sym = "P1"
PS = input(f"Which symmetry need to be applied (P1, P2, P3....) [default={sym}] ")
PS = PS if PS else sym

print(f"Average from folder {min} to {max} with {PS} (y/n)")
resp = input()
if resp.lower() == "n":
    print("See you")
    exit()

# Step 3 — Create Damaver folder with versioning
base_damf = f"Damaver-{min}-{max}"
damf = base_damf
counter = 2

while os.path.exists(damf):
    damf = f"{base_damf}-v{counter}"
    counter += 1

os.mkdir(damf)
print(f"Using folder: {damf}/")

# Step 4 — Copy *-1.cif files
for i in range(min, max + 1):
    folder = f"{i:02d}" if i < 10 else str(i)
    if not os.path.isdir(folder):
        print(f"Warning: Folder {folder} not found. Skipping.")
        continue

    files_to_copy = [file for file in os.listdir(folder) if file.endswith("-1.cif")]
    for file in files_to_copy:
        source_path = os.path.join(folder, file)
        destination_path = os.path.join(damf, file)
        shutil.copyfile(source_path, destination_path)

# Step 5 — Wait
print("Sleeping for 5 seconds...")
time.sleep(5)

# Step 6 — Create damaver script inside folder
damaver_name = f"damaver-{min}-{max}.sh"
damaver_path = os.path.join(damf, damaver_name)
with open(damaver_path, "w") as f:
    f.write("#!/bin/sh\n")
    f.write("damaver *.cif\n")

os.chmod(damaver_path, 0o755)

# Step 7 — Run the damaver script from inside damf
subprocess.run(["sh", damaver_name], cwd=damf, check=False)

# Step 8 — Run Dammin automatically
print("\nRunning Dammin automatically...")

dammin_cmd = [
    "dammin",
    f"../{GN}",
    "--mo=S",
    f"--sy={PS}",
    "--lo=man",
    "--svfile=damaver-global-damstart.cif"
]

result = subprocess.run(dammin_cmd, cwd=damf, check=False)

if result.returncode == 0:
    print("\n✅ Dammin completed successfully.")
else:
    print("\n⚠️ Dammin finished with a non-zero exit code. Check the output.")

# Optional: show final output folder
print(f"\nFinal models and logs are in: {damf}/")