import os

root = "data/age"

for folder in os.listdir(root):
    old_path = os.path.join(root, folder)

    if not os.path.isdir(old_path):
        continue

    new_name = str(int(folder))  # "001" → "1"
    new_path = os.path.join(root, new_name)

    os.rename(old_path, new_path)

print("✅ Dossiers corrigés")