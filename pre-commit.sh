# Check Python version is at least 3.10
PYTHON_VERSION_MIN_MET=$(python3 -c 'import sys; print(sys.version_info[:2] >= (3, 10))')
if [ "$PYTHON_VERSION_MIN_MET" == "False" ]; then
  echo "Python version must be >=3.10, but is $(python3 --version 2>&1)"
  exit 1
fi

# Upgrade pip
# python -m pip install --upgrade pip

# Pin dependencies
# pip freeze -r requirements.txt > requirements.lock

# Code style and linting
black --check --diff src
mypy --install-types --non-interactive --show-error-codes --check-untyped-defs --pretty src
flake8 src
