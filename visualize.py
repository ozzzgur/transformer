# visualize.py
import matplotlib.pyplot as plt


def show_image(dataset, index=0):
    """
    Verilen PyTorch verisetinden belirtilen indeksteki resmi ekrana çizer.
    """
    # İstenen indeksteki resmi ve etiketini çek
    image, label = dataset[index]

    # [3, 32, 32] -> [32, 32, 3] dönüşümü
    image_to_show = image.permute(1, 2, 0)

    # Normalizasyonu geri al (renkler düzelsin)
    image_to_show = image_to_show * 0.5 + 0.5

    # Sınıfın gerçek adını (metin olarak) al
    class_name = dataset.classes[label]

    # Çizim
    plt.figure(figsize=(3, 3))
    plt.imshow(image_to_show)
    plt.title(f"Sınıf: {class_name} (ID: {label})")
    plt.axis('off')
    plt.show()


def check_tensor_shapes(dataloader):
    """
    Fetches a single batch from the dataloader and prints the shapes of the images and labels
    to verify the dimensions before feeding them into the model.
    """
    print("\n--- TENSOR SHAPE CHECK ---")

    # Fetch just one batch of data
    images, labels = next(iter(dataloader))

    print(f"Image Tensor Shape: {images.shape}")
    print("Expected Format: [Batch Size, Channels (RGB), Height, Width]")

    print(f"Label Tensor Shape: {labels.shape}")
    print("Expected Format: [Batch Size]")
    print("--------------------------\n")


import matplotlib.pyplot as plt


def show_patch_embedding(images, img_flat, index=0):
    """
    Visualizes the original image and its flattened patch embedding vectors horizontally.
    This view prioritizes the 'flattened vector' feel of each patch.
    """
    # 1. Get the original image and prepare it for display (Denormalization)
    original_image = images[index].permute(1, 2, 0).detach().cpu().numpy()
    original_image = (original_image * 0.5) + 0.5  # Shift the range from [-1, 1] to [0, 1]

    # 2. Get the flattened matrix from the model (img_flat is 196x768)
    flattened_matrix = img_flat[index].detach().cpu().numpy()
    num_patches, embedding_dim = flattened_matrix.shape

    # 3. Create a side-by-side plot
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))

    # Left plot: Original Image
    axs[0].imshow(original_image)
    axs[0].set_title(f"Original Image (Index: {index})")
    axs[0].axis("off")

    # Right plot: Transposed (Horizontal) Isı Haritası
    # The '.T' transposes the matrix, converting patches into horizontal flattened vectors.
    im = axs[1].imshow(flattened_matrix.T, aspect='auto', cmap='viridis')
    axs[1].set_title(f"Flattened Patches (Vector Dimension: {embedding_dim} x {num_patches} Sequences)")

    # Update axis labels to reflect the new horizontal view
    axs[1].set_ylabel(f"Vector Dimension ({embedding_dim})")
    axs[1].set_xlabel(f"Patch Sequence (0 to {num_patches - 1})")
    fig.colorbar(im, ax=axs[1])

    plt.show()


import matplotlib.pyplot as plt


def show_patchified_image(image, patch_size=16, title="Patchified Image"):
    """
    Visualizes a single image broken down into a 2D grid of patches.
    This mimics the exact 'patch extraction' phase of the Vision Transformer.

    Args:
        image: A single image tensor of shape [Color_Channels, Height, Width].
        patch_size: The size of each square patch (default: 16).
        title: The title to display above the grid.
    """
    # 1. Prepare image for Matplotlib: [C, H, W] -> [H, W, C]
    image_permuted = image.permute(1, 2, 0).detach().cpu().numpy()

    # Denormalize to display colors correctly (shifting [-1, 1] to [0, 1])
    image_permuted = (image_permuted * 0.5) + 0.5

    # 2. Calculate grid dimensions
    img_size = image_permuted.shape[0]  # Assuming square image (224x224)
    num_patches = img_size // patch_size

    assert img_size % patch_size == 0, f"Image size ({img_size}) must be divisible by patch size ({patch_size})"

    # 3. Create a grid of subplots (14x14 grid)
    fig, axs = plt.subplots(nrows=num_patches,
                            ncols=num_patches,
                            figsize=(10, 10),  # Adjusted for a neat display
                            sharex=True,
                            sharey=True)

    # 4. Loop through the image dimensions and plot each patch
    for i, patch_height in enumerate(range(0, img_size, patch_size)):  # iterate through height
        for j, patch_width in enumerate(range(0, img_size, patch_size)):  # iterate through width

            # Extract the specific 16x16 patch
            patch = image_permuted[patch_height:patch_height + patch_size,
            patch_width:patch_width + patch_size,
            :]

            # Plot the patch in the corresponding grid cell
            axs[i, j].imshow(patch)

            # Set up label information (Row and Column numbers)
            axs[i, j].set_ylabel(i + 1, rotation="horizontal", horizontalalignment="right", verticalalignment="center")
            axs[i, j].set_xlabel(j + 1)

            # Remove the pixel ticks for clarity
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            axs[i, j].label_outer()

    # Set the main title
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()  # Ensures labels don't overlap
    plt.show()


import torch
from tqdm.auto import tqdm  # Progress bar

import matplotlib.pyplot as plt


def plot_loss_curves(results: dict):
    """
    Plots training curves of a results dictionary.
    """
    # Extract data from the results dictionary
    loss = results['train_loss']
    test_loss = results['test_loss']

    accuracy = results['train_acc']
    test_accuracy = results['test_acc']

    # FIX: Start epochs from 1 instead of 0 for human readability
    epochs = range(1, len(results['train_loss']) + 1)

    # Setup plot
    plt.figure(figsize=(15, 7))

    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, label='train_loss', marker='o')  # Added markers for clarity
    plt.plot(epochs, test_loss, label='test_loss', marker='o')
    plt.title('Loss')
    plt.xlabel('Epochs')

    # FIX: Force x-axis to show only our exact integer ticks (1, 2, 3...)
    plt.xticks(epochs)
    plt.legend()

    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label='train_accuracy', marker='o')
    plt.plot(epochs, test_accuracy, label='test_accuracy', marker='o')
    plt.title('Accuracy')
    plt.xlabel('Epochs')

    # FIX: Force x-axis to show only exact integer ticks
    plt.xticks(epochs)
    plt.legend()

    plt.show()

def plot_predictions(model: torch.nn.Module,
                     dataloader: torch.utils.data.DataLoader,
                     class_names: list,
                     device: torch.device):
    """
    Takes a single batch from the dataloader, makes predictions,
    and plots 9 images with their truth and predicted labels.
    """
    model.eval()

    # Get one batch of images and labels from the dataloader
    images, labels = next(iter(dataloader))
    images, labels = images.to(device), labels.to(device)

    # Make predictions
    with torch.inference_mode():
        pred_logits = model(images)
        pred_classes = pred_logits.argmax(dim=1)

    # Setup the plot figure
    plt.figure(figsize=(10, 10))

    # Loop through the first 9 images in the batch
    for i in range(9):
        plt.subplot(3, 3, i + 1)

        # Convert PyTorch tensor (C, H, W) to Matplotlib format (H, W, C)
        # Move to CPU so matplotlib can handle it
        img = images[i].cpu().permute(1, 2, 0)
        img = img / 2 + 0.5
        img = torch.clamp(img, 0, 1)

        # Get actual strings for the labels
        truth_label = class_names[labels[i].cpu()]
        pred_label = class_names[pred_classes[i].cpu()]

        # Plot the image
        plt.imshow(img)

        # Color the title green if correct, red if wrong
        title_color = "green" if truth_label == pred_label else "red"

        plt.title(f"Truth: {truth_label}\nPred: {pred_label}",
                  color=title_color,
                  fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


import torch
from tqdm.auto import tqdm  # For progress bars


def train_model(model: torch.nn.Module,
                train_dataloader: torch.utils.data.DataLoader,
                test_dataloader: torch.utils.data.DataLoader,
                optimizer: torch.optim.Optimizer,
                loss_fn: torch.nn.Module,
                epochs: int,
                device: torch.device):
    """
    Trains and tests a PyTorch model, logging the loss and accuracy metrics.
    Includes inner progress bars to track batch processing speed.
    """
    # Create a dictionary to track progress
    results = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    # Outer loop for Epochs
    for epoch in tqdm(range(epochs), desc="Total Epochs"):

        # ==========================================
        #               TRAINING PHASE
        # ==========================================
        model.train()
        train_loss, train_acc = 0, 0

        # INNER LOOP: Added tqdm here to see the batches flowing!
        for batch, (X, y) in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch + 1} - Training", leave=False)):
            X, y = X.to(device), y.to(device)

            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            train_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
            train_acc += (y_pred_class == y).sum().item() / len(y_pred)

        train_loss = train_loss / len(train_dataloader)
        train_acc = train_acc / len(train_dataloader)

        # ==========================================
        #               TESTING PHASE
        # ==========================================
        model.eval()
        test_loss, test_acc = 0, 0

        with torch.inference_mode():
            # INNER LOOP: Added tqdm for testing batches too
            for batch, (X, y) in enumerate(tqdm(test_dataloader, desc=f"Epoch {epoch + 1} - Testing", leave=False)):
                X, y = X.to(device), y.to(device)

                test_pred_logits = model(X)
                loss = loss_fn(test_pred_logits, y)
                test_loss += loss.item()

                test_pred_labels = test_pred_logits.argmax(dim=1)
                test_acc += (test_pred_labels == y).sum().item() / len(test_pred_labels)

        test_loss = test_loss / len(test_dataloader)
        test_acc = test_acc / len(test_dataloader)

        # Print epoch results clearly
        print(f"Epoch: {epoch + 1} | "
              f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f} | "
              f"Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f}")

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)

    return results


import torch
import json
from pathlib import Path


def save_experiment(model: torch.nn.Module,
                    results: dict,
                    model_name: str,
                    results_name: str,
                    target_dir: str = "models"):
    """
    Saves a PyTorch model's state_dict and the training results dictionary.

    Args:
        model: A PyTorch model to be saved.
        results: A dictionary containing training and testing metrics.
        model_name: The filename for the model (should end with .pth).
        results_name: The filename for the results (should end with .json).
        target_dir: The directory where the files will be saved.
    """
    # 1. Create target directory
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    # 2. Create model save path and verify extension
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    # 3. Save the model state_dict()
    print(f"[INFO] Saving model weights to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)

    # 4. Create results save path and verify extension
    assert results_name.endswith(".json"), "results_name should end with '.json'"
    results_save_path = target_dir_path / results_name

    # 5. Save the results dictionary as a JSON file
    print(f"[INFO] Saving training results to: {results_save_path}")
    with open(results_save_path, "w") as f:
        json.dump(results, f)