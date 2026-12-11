import os
import torch
import argparse


def convert_weights(input_path, output_path):
    """
    Converts weights in a PyTorch model by renaming keys ending with '.weight'
    to '.parametrizations.weight.original'.

    Args:
        input_path (str): Path to the input .pth file
        output_path (str, optional): Path to save the modified weights.
            If None, will use input_path with '_converted' suffix
    """
    print(f"Loading weights from {input_path}")
    state_dict = torch.load(input_path, map_location="cpu")

    # Handle the case where the state_dict might be nested in the file
    if not isinstance(state_dict, dict) or "state_dict" in state_dict:
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        else:
            raise ValueError(
                "Unexpected format: file does not contain a state dictionary"
            )

    print("Modifying state dictionary...")
    # Find keys to rename
    keys_to_rename = []
    for key in state_dict.keys():
        if "img_backbone" in key and key.endswith("weight") and "norm" not in key:
            keys_to_rename.append(key)

        if "img_neck" in key and key.endswith("weight") and "norm" not in key:
            keys_to_rename.append(key)
   
        if "input_proj" in key and key.endswith("weight"):
            keys_to_rename.append(key)

    # Update the keys
    for key in keys_to_rename:
        new_key = key.replace(".weight", ".parametrizations.weight.original")
        state_dict[new_key] = state_dict[key]
        del state_dict[key]

    # Print summary of renamed keys
    num_renamed = len(keys_to_rename)
    print(f"\nSummary: Renamed {num_renamed} keys from '.weight' to '.parametrizations.weight.original'")
    
    for key in keys_to_rename:  # Show up to 5 examples
        new_key = key.replace(".weight", ".parametrizations.weight.original")
        print(f"  {key} -> {new_key}")

    print(f"Saving modified weights to {output_path}")
    torch.save(state_dict, output_path)
    print("Conversion completed successfully!")


def main():
    parser = argparse.ArgumentParser(
        description="Convert PyTorch weights to use spectral normalization"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default="work_dirs/petr_vovnet_gridmask_p4_800x320normal/epoch_12.pth",
        help="Path to the input .pth file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="work_dirs/petr_vovnet_gridmask_p4_800x320normal/epoch_12_sn.pth",
        help="Path to save the modified weights (default: input_path with _converted suffix)",
    )

    args = parser.parse_args()
    convert_weights(args.input_path, args.output_path)


if __name__ == "__main__":
    main()
