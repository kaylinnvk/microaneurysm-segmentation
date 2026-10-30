
# Module Interfaces

These are proposed interfaces and may be updated
before model implementation.

## Dataset

A dataset sample should contain:

- image: FloatTensor [3, H, W]
- mask: FloatTensor [1, H, W]
- image_id: str

The mask uses binary labels:
0 = background
1 = microaneurysm

## Coarse U-Net

Input:
- FloatTensor [B, 3, H, W]

Output:
- Logits [B, 1, H, W]

## Patch U-Net

Input:
- FloatTensor [B, 3, P, P]

Output:
- Logits [B, 1, P, P]

## Patch Selector

Input:
- Patch features [N, F]

Output:
- Refinement benefit scores [N]

## Patch Coordinates

- Coordinates refer to the original image.
- (x, y) is the top-left corner.
- Patch dimensions are stored explicitly.
- All modules follow the same coordinate convention.
