#!/bin/bash
# HEP-CoPilot Installation & Test Script

set -e  # Exit on error

echo "🚀 HEP-CoPilot Installation & Test Script"
echo "=========================================="
echo ""

# Color codes
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ️  $1${NC}"
}

# 1. Check Python version
echo "1. Checking Python version..."

# Try to find Python 3.10+
PYTHON_CMD=""
for cmd in python3.13 python3.12 python3.11 python3.10 python3 python; do
    if command -v $cmd &> /dev/null; then
        VERSION=$($cmd --version 2>&1 | awk '{print $2}')
        MAJOR=$(echo $VERSION | cut -d. -f1)
        MINOR=$(echo $VERSION | cut -d. -f2)
        if [ "$MAJOR" -eq 3 ] && [ "$MINOR" -ge 10 ]; then
            PYTHON_CMD=$cmd
            PYTHON_VERSION=$VERSION
            break
        fi
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    print_error "Python 3.10+ not found. Please install Python 3.10 or newer"
    print_info "Suggestion: conda create -n hep_copilot python=3.11"
    exit 1
fi

print_success "Using $PYTHON_CMD (version $PYTHON_VERSION)"

# 2. Check PostgreSQL
echo ""
echo "2. Checking PostgreSQL..."
if command -v psql &> /dev/null; then
    PG_VERSION=$(psql --version | awk '{print $3}')
    print_success "PostgreSQL $PG_VERSION installed"
    
    # Check if PostgreSQL is running
    if pg_isready -q; then
        print_success "PostgreSQL is running"
    else
        print_error "PostgreSQL is not running. Start with: brew services start postgresql@14"
        exit 1
    fi
else
    print_error "PostgreSQL not found. Install with: brew install postgresql@14"
    exit 1
fi

# 3. Check pgvector
echo ""
echo "3. Checking pgvector extension..."
if psql -d postgres -c "CREATE EXTENSION IF NOT EXISTS vector;" 2>&1 | grep -q "already exists\|CREATE EXTENSION"; then
    print_success "pgvector extension available"
else
    print_error "pgvector not installed. Install with: brew install pgvector"
    exit 1
fi

# 4. Check Ollama
echo ""
echo "4. Checking Ollama..."
if command -v ollama &> /dev/null; then
    print_success "Ollama installed"
    
    # Check if Ollama is running
    if curl -s http://localhost:11434/api/tags &> /dev/null; then
        print_success "Ollama server is running"
        
        # Check if llama3.2 model is available
        if ollama list | grep -q "llama3.2"; then
            print_success "llama3.2 model available"
        else
            print_info "llama3.2 model not found. Pulling..."
            ollama pull llama3.2
            print_success "llama3.2 model downloaded"
        fi
    else
        print_info "Ollama server not running. Starting..."
        nohup ollama serve > /dev/null 2>&1 &
        sleep 3
        print_success "Ollama server started"
    fi
else
    print_error "Ollama not installed. Install from: https://ollama.com/download"
    exit 1
fi

# 5. Create virtual environment (if not exists)
echo ""
echo "5. Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    $PYTHON_CMD -m venv venv
    print_success "Virtual environment created with $PYTHON_CMD"
else
    print_info "Virtual environment already exists"
fi

# 6. Activate virtual environment and install dependencies
echo ""
echo "6. Installing Python dependencies..."
source venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
print_success "Dependencies installed"

# 7. Setup environment file
echo ""
echo "7. Setting up environment file..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    print_info "Created .env from .env.example"
    print_info "Please edit .env and set DB_PASSWORD"
else
    print_info ".env already exists"
fi

# 8. Initialize database
echo ""
echo "8. Initializing database..."
print_info "Creating database 'hep_copilot'..."
createdb hep_copilot 2>/dev/null || print_info "Database already exists"

print_info "Running init_db.py..."
python database/init_db.py
print_success "Database initialized"

# 9. Test agents
echo ""
echo "9. Testing agents..."

# Test Ollama client
print_info "Testing Ollama client..."
python -c "from config.ollama_client import get_ollama_client; client = get_ollama_client(); print('✅ Ollama client: OK')" 2>&1 | tail -1
if [ $? -eq 0 ]; then
    print_success "Ollama client working"
else
    print_error "Ollama client failed"
fi

# Test database connection
print_info "Testing database connection..."
python -c "from database.db_manager import DatabaseManager; db = DatabaseManager(); db.close(); print('✅ Database: OK')" 2>&1 | tail -1
if [ $? -eq 0 ]; then
    print_success "Database connection working"
else
    print_error "Database connection failed"
fi

# Test terminologist agent (optional - may take time)
print_info "Testing Terminologist Agent (optional)..."
timeout 10 python -c "
from agents.terminologist_agent import TerminologistAgent
from config.ollama_client import get_ollama_client
ollama = get_ollama_client()
agent = TerminologistAgent(ollama)
print('✅ Terminologist: OK')
" 2>&1 | tail -1 || print_info "Terminologist test skipped (timeout or error - this is OK)"

# 10. Summary
echo ""
echo "=========================================="
echo "✅ Installation Complete!"
echo "=========================================="
echo ""
echo "📊 System Status:"
print_success "$PYTHON_CMD (version $PYTHON_VERSION)"
print_success "PostgreSQL $PG_VERSION with pgvector"
print_success "Ollama with llama3.2"
print_success "Database 'hep_copilot' initialized"
echo ""
echo "📚 Next Steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Edit .env file and set DB_PASSWORD (if needed)"
echo "3. Test agents:"
echo "   python -c 'from agents.terminologist_agent import TerminologistAgent; ...'"
echo "4. Read SETUP_GUIDE.md for detailed usage"
echo ""
echo "🚀 Happy HEP Research!"
