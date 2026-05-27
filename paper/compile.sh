#!/bin/bash
# Compile the Forgetful Networks paper
# Run this script in the paper directory

echo "Compiling Forgetful Networks paper..."

# First pass
pdflatex -interaction=nonstopmode forgetful_networks.tex

# Bibliography
bibtex forgetful_networks

# Second pass (resolve references)
pdflatex -interaction=nonstopmode forgetful_networks.tex

# Third pass (finalize)
pdflatex -interaction=nonstopmode forgetful_networks.tex

echo ""
echo "=========================================="
echo "Compilation complete!"
echo "Output: forgetful_networks.pdf"
echo "=========================================="

# Clean auxiliary files (optional)
# rm -f *.aux *.bbl *.blg *.log *.out *.toc
