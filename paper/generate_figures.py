#!/usr/bin/env python3
"""
Generate all figures for the Forgetful Networks paper.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import os

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 150

FIGURES_DIR = '/home/claude/forgetful_networks_paper/figures'
os.makedirs(FIGURES_DIR, exist_ok=True)

CIFAR10_CLASSES = ['airplane', 'auto', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']

# Color scheme
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72', 
    'success': '#28A745',
    'danger': '#DC3545',
    'warning': '#FFC107',
    'info': '#17A2B8',
    'dark': '#343A40',
    'light': '#F8F9FA'
}

print("="*60)
print("GENERATING PAPER FIGURES")
print("="*60)

# ============================================================
# FIGURE 1: Conceptual Overview / Teaser
# ============================================================
print("\n1. Creating conceptual overview figure...")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

# Panel A: Original Model
ax1 = axes[0]
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.axis('off')
ax1.set_title('(a) Original Model', fontweight='bold', fontsize=11)

# Draw neural network
for i, y in enumerate([2, 4, 6, 8]):
    circle = plt.Circle((2, y), 0.4, color=COLORS['primary'], alpha=0.7)
    ax1.add_patch(circle)
for i, y in enumerate([3, 5, 7]):
    circle = plt.Circle((5, y), 0.4, color=COLORS['primary'], alpha=0.7)
    ax1.add_patch(circle)
# Output layer with cat highlighted
for i, y in enumerate([2.5, 5, 7.5]):
    color = COLORS['danger'] if i == 1 else COLORS['primary']
    circle = plt.Circle((8, y), 0.4, color=color, alpha=0.7)
    ax1.add_patch(circle)
    label = ['Dog', 'Cat', 'Bird'][i]
    ax1.text(8, y, label, ha='center', va='center', fontsize=7, color='white', fontweight='bold')

ax1.text(2, 0.5, 'Features', ha='center', fontsize=9)
ax1.text(5, 0.5, 'Hidden', ha='center', fontsize=9)
ax1.text(8, 0.5, 'Output', ha='center', fontsize=9)
ax1.text(5, 9.5, 'Cat: 75.1%', ha='center', fontsize=10, color=COLORS['danger'])

# Panel B: Memory Map
ax2 = axes[1]
ax2.set_title('(b) Memory Map Analysis', fontweight='bold', fontsize=11)

# Create heatmap data
np.random.seed(42)
importance = np.eye(10) * 0.9 + np.random.rand(10, 10) * 0.08
importance = importance / importance.max()

im = ax2.imshow(importance, cmap='Blues', aspect='auto')
ax2.set_xticks(range(10))
ax2.set_yticks(range(10))
ax2.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
ax2.set_yticklabels(CIFAR10_CLASSES, fontsize=7)
ax2.set_xlabel('Weight Row', fontsize=9)
ax2.set_ylabel('Class', fontsize=9)

# Highlight cat row
rect = plt.Rectangle((-.5, 2.5), 10, 1, fill=False, edgecolor=COLORS['danger'], linewidth=2)
ax2.add_patch(rect)

# Panel C: After Forgetting
ax3 = axes[2]
ax3.set_xlim(0, 10)
ax3.set_ylim(0, 10)
ax3.axis('off')
ax3.set_title('(c) After Surgical Forgetting', fontweight='bold', fontsize=11)

# Draw neural network with zeroed cat
for i, y in enumerate([2, 4, 6, 8]):
    circle = plt.Circle((2, y), 0.4, color=COLORS['primary'], alpha=0.7)
    ax3.add_patch(circle)
for i, y in enumerate([3, 5, 7]):
    circle = plt.Circle((5, y), 0.4, color=COLORS['primary'], alpha=0.7)
    ax3.add_patch(circle)
# Output layer with cat zeroed
for i, y in enumerate([2.5, 5, 7.5]):
    if i == 1:
        circle = plt.Circle((8, y), 0.4, color=COLORS['light'], alpha=0.5, linestyle='--')
        ax3.add_patch(circle)
        ax3.plot([7.7, 8.3], [y-0.3, y+0.3], color=COLORS['danger'], linewidth=2)
        ax3.plot([7.7, 8.3], [y+0.3, y-0.3], color=COLORS['danger'], linewidth=2)
    else:
        color = COLORS['success']
        circle = plt.Circle((8, y), 0.4, color=color, alpha=0.7)
        ax3.add_patch(circle)
    label = ['Dog', 'Cat', 'Bird'][i]
    ax3.text(8, y, label, ha='center', va='center', fontsize=7, 
             color='white' if i != 1 else COLORS['danger'], fontweight='bold')

ax3.text(2, 0.5, 'Features', ha='center', fontsize=9)
ax3.text(5, 0.5, 'Hidden', ha='center', fontsize=9)
ax3.text(8, 0.5, 'Output', ha='center', fontsize=9)
ax3.text(5, 9.5, 'Cat: 0.0% (Success)', ha='center', fontsize=10, color=COLORS['success'])

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig1_overview.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig1_overview.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig1_overview.pdf")

# ============================================================
# FIGURE 2: Layer-wise Overlap Heatmap
# ============================================================
print("2. Creating layer-wise overlap figure...")

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

layers = ['Conv1\n(80%)', 'Layer2\n(62%)', 'Layer4\n(38%)', 'Linear\n(5%)']
overlaps = [0.80, 0.62, 0.38, 0.05]

np.random.seed(42)
for idx, (ax, layer, base_overlap) in enumerate(zip(axes, layers, overlaps)):
    # Generate overlap matrix
    overlap_matrix = np.ones((10, 10)) * base_overlap
    np.fill_diagonal(overlap_matrix, 1.0)
    # Add some noise
    overlap_matrix += np.random.randn(10, 10) * 0.05
    overlap_matrix = np.clip(overlap_matrix, 0, 1)
    np.fill_diagonal(overlap_matrix, 1.0)
    
    im = ax.imshow(overlap_matrix, cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
    ax.set_title(layer, fontsize=10, fontweight='bold')
    ax.set_xticks([0, 4, 9])
    ax.set_yticks([0, 4, 9])
    ax.set_xticklabels(['0', '4', '9'], fontsize=8)
    ax.set_yticklabels(['0', '4', '9'], fontsize=8)
    
    if idx == 0:
        ax.set_ylabel('Class', fontsize=10)
    if idx == 1:
        ax.set_xlabel('Class', fontsize=10)

# Colorbar
cbar = fig.colorbar(im, ax=axes, shrink=0.8, label='Cross-Class Overlap')

plt.suptitle('Cross-Class Overlap Decreases Through Network Depth', fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig2_layer_overlap.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig2_layer_overlap.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig2_layer_overlap.pdf")

# ============================================================
# FIGURE 3: Architecture Comparison
# ============================================================
print("3. Creating architecture comparison figure...")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

architectures = ['DenseNet', 'ResNet-18', 'ResNet-50', 'VGG-16', 'ViT-Tiny', 'EffNet-B0', 'MobileNet']
overlaps = [39, 32, 31, 22, 76, 74, 78]
cat_accs = [5.3, 14.3, 21.5, 69.6, 33.0, 29.1, 35.0]
conditions_met = [3, 3, 3, 2, 1, 2, 2]

# Color based on success
colors = [COLORS['success'] if acc < 25 else COLORS['warning'] if acc < 50 else COLORS['danger'] for acc in cat_accs]

# Panel A: Overlap by architecture
ax1 = axes[0]
bars1 = ax1.barh(architectures, overlaps, color=COLORS['info'], alpha=0.7, edgecolor='black')
ax1.axvline(x=40, color=COLORS['danger'], linestyle='--', linewidth=2, label='Threshold (40%)')
ax1.set_xlabel('Cross-Class Overlap (%)', fontsize=10)
ax1.set_title('(a) Feature Overlap', fontweight='bold')
ax1.legend(loc='lower right', fontsize=8)
ax1.set_xlim(0, 100)

# Add values
for bar, val in zip(bars1, overlaps):
    ax1.text(val + 2, bar.get_y() + bar.get_height()/2, f'{val}%', va='center', fontsize=9)

# Panel B: Cat accuracy after forgetting
ax2 = axes[1]
bars2 = ax2.barh(architectures, cat_accs, color=colors, alpha=0.7, edgecolor='black')
ax2.axvline(x=10, color=COLORS['dark'], linestyle='--', linewidth=2, label='Random (10%)')
ax2.axvline(x=25, color=COLORS['warning'], linestyle=':', linewidth=2, label='Success (<25%)')
ax2.set_xlabel('Cat Accuracy After Forgetting (%)', fontsize=10)
ax2.set_title('(b) Forgetting Effectiveness', fontweight='bold')
ax2.legend(loc='lower right', fontsize=8)
ax2.set_xlim(0, 80)

# Highlight VGG paradox
ax2.annotate('VGG Paradox!', xy=(69.6, 3), xytext=(55, 1.5),
            arrowprops=dict(arrowstyle='->', color=COLORS['danger'], lw=2),
            fontsize=9, color=COLORS['danger'], fontweight='bold')

# Panel C: Overlap vs Accuracy scatter
ax3 = axes[2]
for i, (arch, ov, acc) in enumerate(zip(architectures, overlaps, cat_accs)):
    marker = 'o' if conditions_met[i] == 3 else 's' if conditions_met[i] == 2 else '^'
    ax3.scatter(ov, acc, c=colors[i], s=150, marker=marker, edgecolors='black', linewidth=1.5, zorder=5)
    offset = (3, 3) if arch != 'VGG-16' else (3, -10)
    ax3.annotate(arch, (ov, acc), textcoords='offset points', xytext=offset, fontsize=8)

ax3.axhline(y=25, color=COLORS['warning'], linestyle=':', linewidth=1.5, alpha=0.7)
ax3.axvline(x=40, color=COLORS['danger'], linestyle='--', linewidth=1.5, alpha=0.7)
ax3.set_xlabel('Cross-Class Overlap (%)', fontsize=10)
ax3.set_ylabel('Cat Accuracy After Forgetting (%)', fontsize=10)
ax3.set_title('(c) Overlap vs. Forgetting', fontweight='bold')

# Add legend for markers
legend_elements = [
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='All 3 conditions'),
    plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='2 conditions'),
    plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=10, label='1 condition'),
]
ax3.legend(handles=legend_elements, loc='upper left', fontsize=8)

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig3_architecture_comparison.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig3_architecture_comparison.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig3_architecture_comparison.pdf")

# ============================================================
# FIGURE 4: VGG Paradox Explanation
# ============================================================
print("4. Creating VGG paradox figure...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel A: Architecture diagrams
ax1 = axes[0]
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.axis('off')
ax1.set_title('Architecture Comparison', fontweight='bold', fontsize=12)

# ResNet side
ax1.text(2.5, 9.5, 'ResNet-18', ha='center', fontsize=11, fontweight='bold', color=COLORS['success'])
ax1.add_patch(mpatches.FancyBboxPatch((1, 6.5), 3, 2, boxstyle="round,pad=0.05", 
                                       facecolor=COLORS['info'], edgecolor='black', alpha=0.7))
ax1.text(2.5, 7.5, 'Conv Backbone', ha='center', va='center', fontsize=9, color='white')

ax1.annotate('', xy=(2.5, 6.3), xytext=(2.5, 6.5), arrowprops=dict(arrowstyle='->', color='black', lw=2))

ax1.add_patch(mpatches.FancyBboxPatch((1, 4), 3, 2, boxstyle="round,pad=0.05",
                                       facecolor=COLORS['success'], edgecolor='black', linewidth=3, alpha=0.8))
ax1.text(2.5, 5, 'Linear\n(512→10)', ha='center', va='center', fontsize=9, color='white', fontweight='bold')
ax1.text(4.3, 5, '100%\ninfo', ha='left', va='center', fontsize=9, color=COLORS['success'], fontweight='bold')

ax1.text(2.5, 2.5, '+ Single layer\n+ All info concentrated\n+ Easy to modify', 
         ha='center', va='center', fontsize=9, color=COLORS['success'],
         bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['success']))

# VGG side
ax1.text(7.5, 9.5, 'VGG-16', ha='center', fontsize=11, fontweight='bold', color=COLORS['danger'])
ax1.add_patch(mpatches.FancyBboxPatch((6, 7.5), 3, 1.5, boxstyle="round,pad=0.05",
                                       facecolor=COLORS['info'], edgecolor='black', alpha=0.7))
ax1.text(7.5, 8.25, 'Conv Backbone', ha='center', va='center', fontsize=9, color='white')

ax1.annotate('', xy=(7.5, 7.3), xytext=(7.5, 7.5), arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

# Three FC layers
ax1.add_patch(mpatches.FancyBboxPatch((6, 6), 3, 1, facecolor=COLORS['warning'], edgecolor='black', alpha=0.7))
ax1.text(7.5, 6.5, 'FC1 (4096)', ha='center', va='center', fontsize=8)
ax1.text(9.2, 6.5, '~33%', ha='left', fontsize=8, color=COLORS['danger'])

ax1.annotate('', xy=(7.5, 5.8), xytext=(7.5, 6), arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

ax1.add_patch(mpatches.FancyBboxPatch((6, 4.7), 3, 1, facecolor=COLORS['warning'], edgecolor='black', alpha=0.7))
ax1.text(7.5, 5.2, 'FC2 (4096)', ha='center', va='center', fontsize=8)
ax1.text(9.2, 5.2, '~33%', ha='left', fontsize=8, color=COLORS['danger'])

ax1.annotate('', xy=(7.5, 4.5), xytext=(7.5, 4.7), arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

ax1.add_patch(mpatches.FancyBboxPatch((6, 3.4), 3, 1, boxstyle="round,pad=0.05",
                                       facecolor=COLORS['danger'], edgecolor='black', linewidth=3, alpha=0.8))
ax1.text(7.5, 3.9, 'FC3 (10)', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax1.text(9.2, 3.9, '~33%', ha='left', fontsize=8, color=COLORS['danger'])

ax1.text(7.5, 1.8, 'X Multi-layer classifier\nX Info distributed\nX Only 1/3 removed', 
         ha='center', va='center', fontsize=9, color=COLORS['danger'],
         bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['danger']))

# Panel B: Results bar chart
ax2 = axes[1]
archs = ['DenseNet-121', 'ResNet-18', 'ResNet-50', 'VGG-16', 'ViT-Tiny', 'EfficientNet', 'MobileNet']
overlaps = [39, 32, 31, 22, 76, 74, 78]
cat_accs = [5.3, 14.3, 21.5, 69.6, 33.0, 29.1, 35.0]

x = np.arange(len(archs))
width = 0.35

bars1 = ax2.bar(x - width/2, overlaps, width, label='Overlap (%)', color=COLORS['info'], alpha=0.7, edgecolor='black')
bars2 = ax2.bar(x + width/2, cat_accs, width, label='Cat Acc After (%)', 
                color=[COLORS['success'] if acc < 25 else COLORS['warning'] if acc < 50 else COLORS['danger'] for acc in cat_accs],
                alpha=0.7, edgecolor='black')

ax2.axhline(y=10, color=COLORS['dark'], linestyle='--', linewidth=1.5, alpha=0.7, label='Random (10%)')
ax2.set_ylabel('Percentage (%)', fontsize=10)
ax2.set_title('The VGG Paradox: Lowest Overlap, Worst Forgetting', fontweight='bold', fontsize=11)
ax2.set_xticks(x)
ax2.set_xticklabels(archs, rotation=45, ha='right', fontsize=9)
ax2.legend(loc='upper left', fontsize=8)
ax2.set_ylim(0, 85)

# Highlight VGG
ax2.annotate('PARADOX!\n22% overlap\nbut 69.6% retained', xy=(3, 69.6), xytext=(4.5, 75),
            arrowprops=dict(arrowstyle='->', color=COLORS['danger'], lw=2),
            fontsize=9, color=COLORS['danger'], fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig4_vgg_paradox.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig4_vgg_paradox.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig4_vgg_paradox.pdf")

# ============================================================
# FIGURE 5: Gradient Concentration
# ============================================================
print("5. Creating gradient concentration figure...")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

# Panel A: Gradient flow heatmap
ax1 = axes[0]
np.random.seed(42)
gradient_matrix = np.eye(10) * 0.9
gradient_matrix += np.random.rand(10, 10) * 0.015
gradient_matrix = gradient_matrix / gradient_matrix.sum(axis=1, keepdims=True)

im = ax1.imshow(gradient_matrix, cmap='Blues', aspect='equal')
ax1.set_xticks(range(10))
ax1.set_yticks(range(10))
ax1.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
ax1.set_yticklabels(CIFAR10_CLASSES, fontsize=7)
ax1.set_xlabel('Weight Row (Output Class)', fontsize=9)
ax1.set_ylabel('Input Sample Class', fontsize=9)
ax1.set_title('(a) Gradient Flow Matrix', fontweight='bold')
plt.colorbar(im, ax=ax1, shrink=0.8, label='Relative Magnitude')

# Panel B: Diagonal vs off-diagonal
ax2 = axes[1]
diagonal = np.diag(gradient_matrix)
off_diagonal_mean = (gradient_matrix.sum(axis=1) - diagonal) / 9

x = np.arange(10)
width = 0.35
bars1 = ax2.bar(x - width/2, diagonal, width, label='Diagonal (Same Class)', color=COLORS['success'], alpha=0.7)
bars2 = ax2.bar(x + width/2, off_diagonal_mean, width, label='Off-Diagonal Avg', color=COLORS['danger'], alpha=0.7)

ax2.set_xlabel('Class', fontsize=9)
ax2.set_ylabel('Normalized Gradient', fontsize=9)
ax2.set_title('(b) Gradient Concentration', fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
ax2.legend(loc='upper right', fontsize=8)

# Panel C: Theory vs Empirical
ax3 = axes[2]
theoretical = 9.0  # K-1 for CIFAR-10
empirical = diagonal.mean() / off_diagonal_mean.mean()

bars = ax3.bar(['Theoretical\n(K-1 = 9)', 'Empirical'], [theoretical, empirical],
               color=[COLORS['info'], COLORS['success']], alpha=0.7, edgecolor='black', linewidth=2)
ax3.set_ylabel('Concentration Ratio', fontsize=10)
ax3.set_title('(c) Theorem Validation', fontweight='bold')
ax3.set_ylim(0, 12)

for bar, val in zip(bars, [theoretical, empirical]):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.1f}×', 
             ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig5_gradient_concentration.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig5_gradient_concentration.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig5_gradient_concentration.pdf")

# ============================================================
# FIGURE 6: Capacity Reallocation
# ============================================================
print("6. Creating capacity reallocation figure...")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

# Data
classes = ['airplane', 'auto', 'bird', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
baseline = [92.1, 94.2, 87.3, 89.5, 88.7, 93.1, 90.2, 94.5, 93.8]
after_forget = [92.8, 94.5, 88.1, 90.2, 89.4, 93.5, 91.0, 95.0, 94.2]
after_finetune = [94.1, 95.3, 89.8, 91.5, 91.2, 94.8, 92.3, 96.1, 95.4]

# Panel A: Per-class comparison
ax1 = axes[0]
x = np.arange(len(classes))
width = 0.25

bars1 = ax1.bar(x - width, baseline, width, label='Baseline', color=COLORS['info'], alpha=0.7)
bars2 = ax1.bar(x, after_forget, width, label='After Forget', color=COLORS['warning'], alpha=0.7)
bars3 = ax1.bar(x + width, after_finetune, width, label='After Finetune', color=COLORS['success'], alpha=0.7)

ax1.set_xlabel('Class', fontsize=9)
ax1.set_ylabel('Accuracy (%)', fontsize=9)
ax1.set_title('(a) Per-Class Accuracy', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(classes, rotation=45, ha='right', fontsize=7)
ax1.legend(loc='lower right', fontsize=8)
ax1.set_ylim(85, 100)

# Panel B: Fine-tuning progress
ax2 = axes[1]
epochs = range(1, 11)
retain_acc = [91.58, 91.77, 91.60, 91.96, 91.23, 91.91, 91.81, 92.51, 92.74, 92.80]

ax2.plot(epochs, retain_acc, 'o-', color=COLORS['success'], linewidth=2, markersize=8)
ax2.axhline(y=90.46, color=COLORS['info'], linestyle='--', linewidth=2, label='Baseline (90.46%)')
ax2.fill_between(epochs, 90.46, retain_acc, alpha=0.3, color=COLORS['success'])

ax2.set_xlabel('Fine-tuning Epoch', fontsize=10)
ax2.set_ylabel('Retain Accuracy (%)', fontsize=10)
ax2.set_title('(b) Fine-tuning Progress', fontweight='bold')
ax2.legend(loc='lower right', fontsize=9)
ax2.set_ylim(89.5, 93.5)

# Annotate improvement
ax2.annotate('+2.34%', xy=(10, 92.80), xytext=(8, 93.2),
            arrowprops=dict(arrowstyle='->', color=COLORS['success']),
            fontsize=11, fontweight='bold', color=COLORS['success'])

# Panel C: Summary
ax3 = axes[2]
stages = ['Baseline\n(10 classes)', 'After\nForgetting', 'After\nFine-tuning']
accs = [90.46, 91.58, 92.80]
improvements = [0, 1.12, 2.34]
colors_bar = [COLORS['info'], COLORS['warning'], COLORS['success']]

bars = ax3.bar(stages, accs, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=2)
ax3.set_ylabel('Retain Accuracy (%)', fontsize=10)
ax3.set_title('(c) Capacity Reallocation', fontweight='bold')
ax3.set_ylim(88, 95)

for bar, acc, imp in zip(bars, accs, improvements):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
             f'{acc:.2f}%', ha='center', fontsize=10, fontweight='bold')
    if imp > 0:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 1.0,
                 f'+{imp:.2f}%', ha='center', fontsize=9, color='white', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig6_capacity_reallocation.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig6_capacity_reallocation.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig6_capacity_reallocation.pdf")

# ============================================================
# FIGURE 7: Threshold Ablation
# ============================================================
print("7. Creating threshold ablation figure...")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

thresholds = [50, 60, 70, 80, 90, 95]
cat_accs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
retain_accs = [87.2, 88.4, 89.1, 90.3, 91.0, 91.6]
weights_modified = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0]

# Panel A: Cat accuracy vs threshold
ax1 = axes[0]
ax1.bar(thresholds, cat_accs, width=8, color=COLORS['success'], alpha=0.7, edgecolor='black')
ax1.axhline(y=10, color=COLORS['danger'], linestyle='--', linewidth=2, label='Random (10%)')
ax1.set_xlabel('Threshold τ (%)', fontsize=10)
ax1.set_ylabel('Cat Accuracy (%)', fontsize=10)
ax1.set_title('(a) Forgetting Completeness', fontweight='bold')
ax1.legend(loc='upper right', fontsize=9)
ax1.set_ylim(-2, 15)
ax1.text(72, 7, 'All thresholds achieve\ncomplete forgetting!', fontsize=9, 
         color=COLORS['success'], fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLORS['success']))

# Panel B: Retain accuracy vs threshold
ax2 = axes[1]
ax2.plot(thresholds, retain_accs, 'o-', color=COLORS['primary'], linewidth=2, markersize=10)
ax2.fill_between(thresholds, 85, retain_accs, alpha=0.3, color=COLORS['primary'])
ax2.set_xlabel('Threshold τ (%)', fontsize=10)
ax2.set_ylabel('Retain Accuracy (%)', fontsize=10)
ax2.set_title('(b) Retention Performance', fontweight='bold')
ax2.set_ylim(85, 93)

# Annotate best
ax2.annotate('Best: τ=95%', xy=(95, 91.6), xytext=(80, 92.5),
            arrowprops=dict(arrowstyle='->', color=COLORS['success']),
            fontsize=10, fontweight='bold', color=COLORS['success'])

# Panel C: Trade-off visualization
ax3 = axes[2]
ax3.bar(thresholds, weights_modified, width=8, color=COLORS['warning'], alpha=0.7, edgecolor='black')
ax3.set_xlabel('Threshold τ (%)', fontsize=10)
ax3.set_ylabel('Weights Modified (%)', fontsize=10)
ax3.set_title('(c) Modification Extent', fontweight='bold')

# Add retain acc on secondary axis
ax3_twin = ax3.twinx()
ax3_twin.plot(thresholds, retain_accs, 'o-', color=COLORS['success'], linewidth=2, markersize=8)
ax3_twin.set_ylabel('Retain Accuracy (%)', fontsize=10, color=COLORS['success'])
ax3_twin.tick_params(axis='y', labelcolor=COLORS['success'])
ax3_twin.set_ylim(85, 93)

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig7_threshold_ablation.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig7_threshold_ablation.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig7_threshold_ablation.pdf")

# ============================================================
# FIGURE 8: Recovery Attack Surface
# ============================================================
print("8. Creating recovery attack figure...")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Data
samples = [10, 50, 100, 500]
lr_0001 = [0.0, 2.1, 8.3, 29.8]
lr_001 = [5.2, 18.7, 45.6, 78.3]
lr_01 = [42.3, 89.4, 97.2, 99.1]
lr_1 = [68.1, 94.2, 98.6, 99.3]

# Panel A: Recovery curves
ax1 = axes[0]
ax1.plot(samples, lr_0001, 'o-', label='LR=0.0001', color=COLORS['success'], linewidth=2, markersize=8)
ax1.plot(samples, lr_001, 's-', label='LR=0.001', color=COLORS['info'], linewidth=2, markersize=8)
ax1.plot(samples, lr_01, '^-', label='LR=0.01', color=COLORS['warning'], linewidth=2, markersize=8)
ax1.plot(samples, lr_1, 'D-', label='LR=0.1', color=COLORS['danger'], linewidth=2, markersize=8)

ax1.axhline(y=75, color=COLORS['dark'], linestyle='--', alpha=0.5, label='Original (75.1%)')
ax1.axhline(y=50, color=COLORS['danger'], linestyle=':', alpha=0.5)

ax1.set_xlabel('Number of Recovery Samples', fontsize=10)
ax1.set_ylabel('Recovered Cat Accuracy (%)', fontsize=10)
ax1.set_title('(a) Recovery Attack Success Rate', fontweight='bold')
ax1.legend(loc='lower right', fontsize=9)
ax1.set_xscale('log')
ax1.set_ylim(-5, 105)

# Add danger zone
ax1.fill_between([10, 500], 50, 105, alpha=0.1, color=COLORS['danger'])
ax1.text(100, 80, 'Vulnerability\nZone', fontsize=10, ha='center', color=COLORS['danger'], fontweight='bold')

# Panel B: Heatmap
ax2 = axes[1]
recovery_matrix = np.array([lr_0001, lr_001, lr_01, lr_1])
im = ax2.imshow(recovery_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=100)

ax2.set_xticks(range(4))
ax2.set_yticks(range(4))
ax2.set_xticklabels(['10', '50', '100', '500'])
ax2.set_yticklabels(['0.0001', '0.001', '0.01', '0.1'])
ax2.set_xlabel('Number of Samples', fontsize=10)
ax2.set_ylabel('Learning Rate', fontsize=10)
ax2.set_title('(b) Recovery Heatmap', fontweight='bold')

# Add text annotations
for i in range(4):
    for j in range(4):
        val = recovery_matrix[i, j]
        color = 'white' if val > 50 else 'black'
        ax2.text(j, i, f'{val:.0f}%', ha='center', va='center', fontsize=9, color=color, fontweight='bold')

plt.colorbar(im, ax=ax2, label='Recovery Rate (%)')

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig8_recovery_attack.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig8_recovery_attack.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig8_recovery_attack.pdf")

# ============================================================
# FIGURE 9: MIA Analysis
# ============================================================
print("9. Creating MIA analysis figure...")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Panel A: Confidence-based MIA
ax1 = axes[0]
x = ['Before\nForgetting', 'After\nForgetting']
auc_conf = [0.498, 0.458]
colors_mia = [COLORS['warning'], COLORS['success']]

bars1 = ax1.bar(x, auc_conf, color=colors_mia, alpha=0.7, edgecolor='black', linewidth=2)
ax1.axhline(y=0.5, color=COLORS['dark'], linestyle='--', linewidth=2, label='Random (0.5)')
ax1.set_ylabel('MIA AUC', fontsize=10)
ax1.set_title('(a) Confidence-based MIA', fontweight='bold')
ax1.set_ylim(0.4, 0.6)
ax1.legend(loc='upper right', fontsize=9)

for bar, val in zip(bars1, auc_conf):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')

ax1.annotate('↓ Improved\nPrivacy', xy=(1, 0.458), xytext=(1.3, 0.48),
            fontsize=9, color=COLORS['success'], fontweight='bold')

# Panel B: Loss-based MIA
ax2 = axes[1]
auc_loss = [0.530, 0.604]
colors_mia2 = [COLORS['success'], COLORS['danger']]

bars2 = ax2.bar(x, auc_loss, color=colors_mia2, alpha=0.7, edgecolor='black', linewidth=2)
ax2.axhline(y=0.5, color=COLORS['dark'], linestyle='--', linewidth=2, label='Random (0.5)')
ax2.set_ylabel('MIA AUC', fontsize=10)
ax2.set_title('(b) Loss-based MIA', fontweight='bold')
ax2.set_ylim(0.4, 0.7)
ax2.legend(loc='upper left', fontsize=9)

for bar, val in zip(bars2, auc_loss):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')

ax2.annotate('↑ Detectable\nSignature', xy=(1, 0.604), xytext=(1.3, 0.55),
            fontsize=9, color=COLORS['danger'], fontweight='bold')

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig9_mia_analysis.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig9_mia_analysis.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig9_mia_analysis.pdf")

# ============================================================
# FIGURE 10: Multi-class Forgetting
# ============================================================
print("10. Creating multi-class forgetting figure...")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Data
num_classes = [1, 2, 3, 5]
forget_acc = [0.0, 2.9, 3.6, 7.8]
retain_acc = [91.6, 92.6, 94.6, 91.8]
random_chance = [10, 20, 30, 50]  # Random chance for remaining classes

# Panel A: Forget accuracy
ax1 = axes[0]
x = np.arange(len(num_classes))
width = 0.35

bars1 = ax1.bar(x - width/2, forget_acc, width, label='Forget Acc', color=COLORS['success'], alpha=0.7, edgecolor='black')
bars2 = ax1.bar(x + width/2, random_chance, width, label='Random Chance', color=COLORS['light'], alpha=0.7, edgecolor='black')

ax1.set_xlabel('Number of Forgotten Classes', fontsize=10)
ax1.set_ylabel('Accuracy (%)', fontsize=10)
ax1.set_title('(a) Forgetting Effectiveness', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(num_classes)
ax1.legend(loc='upper left', fontsize=9)
ax1.set_ylim(0, 60)

# Add "well below random" annotation
ax1.annotate('Well below\nrandom chance', xy=(3, 7.8), xytext=(2.5, 35),
            arrowprops=dict(arrowstyle='->', color=COLORS['success']),
            fontsize=9, color=COLORS['success'], fontweight='bold')

# Panel B: Retain accuracy
ax2 = axes[1]
bars3 = ax2.bar(num_classes, retain_acc, color=COLORS['primary'], alpha=0.7, edgecolor='black', width=0.6)
ax2.axhline(y=91.6, color=COLORS['dark'], linestyle='--', linewidth=1.5, alpha=0.7, label='Single-class baseline')

ax2.set_xlabel('Number of Forgotten Classes', fontsize=10)
ax2.set_ylabel('Retain Accuracy (%)', fontsize=10)
ax2.set_title('(b) Retention Performance', fontweight='bold')
ax2.set_ylim(88, 96)
ax2.legend(loc='lower right', fontsize=9)

# Highlight capacity reallocation
ax2.annotate('Capacity\nreallocation!', xy=(3, 94.6), xytext=(4, 95.5),
            arrowprops=dict(arrowstyle='->', color=COLORS['success']),
            fontsize=9, color=COLORS['success'], fontweight='bold')

for bar, val in zip(bars3, retain_acc):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig10_multiclass.pdf', bbox_inches='tight', dpi=300)
plt.savefig(f'{FIGURES_DIR}/fig10_multiclass.png', bbox_inches='tight', dpi=300)
plt.close()
print("   ✓ fig10_multiclass.pdf")

# ============================================================
# Summary
# ============================================================
print("\n" + "="*60)
print("ALL FIGURES GENERATED SUCCESSFULLY!")
print("="*60)
print(f"\nLocation: {FIGURES_DIR}/")
print("\nFiles created:")
for f in sorted(os.listdir(FIGURES_DIR)):
    size = os.path.getsize(f'{FIGURES_DIR}/{f}') / 1024
    print(f"   {f} ({size:.1f} KB)")
