import os
import argparse
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs



def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    canonical_smi = Chem.MolToSmiles(mol, canonical=True)

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius,
        nBits=n_bits
    )

    return fp, canonical_smi

def extract_unique_smiles_from_sdf_folder(input_dir, output_file, recursive=False):
    unique_smiles = set()
    total_files = 0
    total_mols = 0
    kept_mols = 0
    dropped_mols = 0

    if recursive:
        sdf_files = []
        for root, _, files in os.walk(input_dir):
            for name in files:
                if name.lower().endswith(".sdf"):
                    sdf_files.append(os.path.join(root, name))
    else:
        sdf_files = [
            os.path.join(input_dir, name)
            for name in os.listdir(input_dir)
            if name.lower().endswith(".sdf")
        ]

    sdf_files.sort()
    total_files = len(sdf_files)

    if total_files == 0:
        print(f"未找到 sdf 文件: {input_dir}")
        return

    for sdf_path in sdf_files:
        print(f"正在处理: {sdf_path}")
        try:
            supplier = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=False)
        except Exception as e:
            print(f"读取失败: {sdf_path}, 错误: {e}")
            continue

        for mol in supplier:
            total_mols += 1

            if mol is None:
                dropped_mols += 1
                continue

            try:
                # 先复制，避免原对象被意外修改
                mol = Chem.Mol(mol)

                # # 只保留能够 sanitize 的分子
                # Chem.SanitizeMol(mol)
                #
                # # sanitize 成功后再补氢
                mol_no_h = Chem.RemoveHs(mol)
                Chem.SanitizeMol(mol_no_h)

                # 用带显式氢的 canonical SMILES 去重
                smiles = Chem.MolToSmiles(
                    mol_no_h,
                    canonical=True,
                    allHsExplicit=True
                )

                if smiles:
                    unique_smiles.add(smiles)
                    kept_mols += 1
                else:
                    dropped_mols += 1

            except Exception:
                dropped_mols += 1
                continue

    mol_ref = Chem.MolFromMolFile('C35.sdf')
    smiles_ref = Chem.MolToSmiles(mol_ref)
    query_fp, _ = smiles_to_morgan_fp(smiles_ref, 2, 2048)
    results = []
    for smi in unique_smiles:
        smi = str(smi).strip()
        if not smi:
            continue

        fp, canonical_smi = smiles_to_morgan_fp(smi, 2, 2048)
        if fp is None:
            results.append({
                "input_smiles": smi,
                "canonical_smiles": None,
                "similarity": None,
                "valid": False
            })
            continue

        sim = DataStructs.TanimotoSimilarity(query_fp, fp)

        results.append({
            "input_smiles": smi,
            "canonical_smiles": canonical_smi,
            "similarity": sim,
            "valid": True
        })


    with open(output_file, "w", encoding="utf-8") as f:
        for smi in sorted(unique_smiles):
            f.write(smi + "\n")

    print("\n处理完成")
    print(f"SDF 文件数: {total_files}")
    print(f"分子总数: {total_mols}")
    print(f"保留分子数（sanitize 成功）: {kept_mols}")
    print(f"丢弃分子数（sanitize 失败或无效）: {dropped_mols}")
    print(f"去重后 SMILES 数: {len(unique_smiles)}")
    print(f"结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="读取文件夹中的 SDF，只保留可 sanitize 的分子，补氢后提取 SMILES 并去重")
    parser.add_argument("--input_dir", type=str, required=True, help="SDF 文件夹路径")
    parser.add_argument("--output_file", type=str, default="unique_smiles.txt", help="输出的 SMILES 文件")
    parser.add_argument("--recursive", action="store_true", help="是否递归读取子文件夹")
    args = parser.parse_args()

    extract_unique_smiles_from_sdf_folder(
        input_dir=args.input_dir,
        output_file=args.output_file,
        recursive=args.recursive
    )


if __name__ == "__main__":
    main()