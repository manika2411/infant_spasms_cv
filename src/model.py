import torch
import torch.nn as nn
from torchvision.models.video import r3d_18
from torchvision.models.video import R3D_18_Weights


def create_model(num_classes=2, freeze_backbone=True):
    """
    Create a pretrained R3D-18 model for binary classification.

    Args:
        num_classes: Number of output classes.
        freeze_backbone: Whether to freeze pretrained layers initially.

    Returns:
        Modified R3D-18 model.
    """

    # Load R3D-18 pretrained on Kinetics-400
    weights = R3D_18_Weights.DEFAULT

    model = r3d_18(weights=weights)

    # Freeze pretrained backbone
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace final classification layer
    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    # Make sure the new classifier is trainable
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


if __name__ == "__main__":

    print("=" * 70)
    print("TESTING R3D-18 MODEL")
    print("=" * 70)

    model = create_model(
        num_classes=2,
        freeze_backbone=True
    )

    print("\nModel created successfully!")

    # Count parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")

    print("\nFinal classifier:")
    print(model.fc)

    # --------------------------------------------------------
    # Test with a dummy video
    # --------------------------------------------------------

    print("\nCreating dummy input...")

    # [Batch, Channels, Time, Height, Width]
    dummy_input = torch.randn(
        1,
        3,
        16,
        112,
        112
    )

    print(f"Input shape: {dummy_input.shape}")

    print("\nRunning forward pass...")

    with torch.no_grad():

        output = model(dummy_input)

    print(f"Output shape: {output.shape}")
    print(f"Output: {output}")

    expected_shape = (1, 2)

    print(
        f"\nExpected output shape: {expected_shape}"
    )

    if tuple(output.shape) == expected_shape:

        print("\nSUCCESS!")
        print("R3D-18 is ready for binary classification.")

    else:

        print("\nERROR!")
        print("Unexpected output shape.")

    print("=" * 70)