"""
Enhanced LaTeX parser for particle physics papers
Combines features from phase_3/MAIN/process_file.py + clean_code/process_file.py
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path

from utils.logger import logger


class LaTeXCleaner:
    """Small LaTeX-to-text cleaner used by the public parser."""

    _command_with_arg = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}")
    _command = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?")
    _math_delimiters = re.compile(r"(\$|\\\[|\\\]|\\\(|\\\))")

    def clean(self, text: str) -> str:
        """Remove common LaTeX markup while preserving readable content."""

        if not text:
            return ""

        cleaned = text
        for _ in range(4):
            new = self._command_with_arg.sub(r"\1", cleaned)
            if new == cleaned:
                break
            cleaned = new

        cleaned = self._command.sub("", cleaned)
        cleaned = self._math_delimiters.sub("", cleaned)
        cleaned = cleaned.replace("~", " ")
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip()


class LaTeXParser:
    """Parse LaTeX physics papers into structured JSON"""
    
    def __init__(self):
        self.cleaner = LaTeXCleaner()
        
        # Regex patterns
        self.section_pattern = re.compile(
            r'\\(section|subsection|subsubsection)\*?\{([^}]+)\}'
        )
        self.equation_pattern = re.compile(
            r'\\begin\{(equation|align|gather|eqnarray)\*?\}(.*?)\\end\{\1\*?\}',
            re.DOTALL
        )
        self.inline_math_pattern = re.compile(r'\$([^$]+)\$')
        self.table_pattern = re.compile(
            r'\\begin\{table\*?\}(.*?)\\end\{table\*?\}',
            re.DOTALL
        )
        self.tabular_pattern = re.compile(
            r'\\begin\{tabular\}(.*?)\\end\{tabular\}',
            re.DOTALL
        )
        self.figure_pattern = re.compile(
            r'\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}',
            re.DOTALL
        )
        self.caption_pattern = re.compile(r'\\caption\{([^}]+)\}')
        self.label_pattern = re.compile(r'\\label\{([^}]+)\}')
        self.ref_pattern = re.compile(r'\\(ref|eqref|cite)\{([^}]+)\}')
    
    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """
        Parse a LaTeX file into structured data
        
        Args:
            file_path: Path to .tex file
        
        Returns:
            {
                'title': str,
                'abstract': str,
                'sections': [{'title': str, 'content': str, 'level': int, 'position': int}],
                'equations': [{'latex': str, 'label': str, 'context': str}],
                'tables': [{'caption': str, 'label': str, 'rows': List[List[str]]}],
                'figures': [{'caption': str, 'label': str, 'graphics_path': str}],
                'cross_references': [{'source_type': str, 'source_label': str, 'target_label': str}],
                'raw_text': str
            }
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        logger.info(f"Parsing LaTeX file: {file_path}")
        
        # Read raw content
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()
        
        # Remove comments
        raw_text = self._remove_comments(raw_text)

        # Expand \input / \include for multi-file projects (best-effort)
        try:
            raw_text = self._expand_inputs(raw_text, base_dir=file_path.parent)
        except Exception as e:
            logger.warning(f"Failed to expand inputs/includes: {e}")
        
        # Extract components
        paper = {
            'title': self._extract_title(raw_text),
            'abstract': self._extract_abstract(raw_text),
            'sections': self._extract_sections(raw_text),
            'equations': self._extract_equations(raw_text),
            'tables': self._extract_tables(raw_text),
            'figures': self._extract_figures(raw_text),
            'cross_references': self._extract_cross_references(raw_text),
            'raw_text': raw_text
        }
        
        logger.info(f"Parsed: {len(paper['sections'])} sections, "
                   f"{len(paper['equations'])} equations, "
                   f"{len(paper['tables'])} tables, "
                   f"{len(paper['figures'])} figures")
        
        return paper

    def _expand_inputs(self, text: str, base_dir: Path, max_depth: int = 6) -> str:
        r"""Best-effort expansion of \input{...} and \include{...}.

        This improves extraction for arXiv sources that split content into chapters.
        We keep it conservative to avoid infinite recursion.
        """
        if max_depth <= 0:
            return text

        visited = set()

        pattern = re.compile(r"\\(input|include)\{([^}]+)\}")

        def _read_tex(rel: str) -> str:
            rel = (rel or '').strip()
            if not rel:
                return ''
            # Normalize file name
            if not rel.endswith('.tex'):
                rel2 = rel + '.tex'
            else:
                rel2 = rel

            p = (base_dir / rel2).resolve()
            if p in visited:
                return ''
            visited.add(p)
            if not p.exists():
                return ''
            try:
                txt = p.read_text(encoding='utf-8', errors='replace')
            except Exception:
                return ''
            txt = self._remove_comments(txt)
            # Recurse with new base_dir (important for relative includes)
            try:
                return self._expand_inputs(txt, base_dir=p.parent, max_depth=max_depth - 1)
            except Exception:
                return txt

        def _replace(m: re.Match) -> str:
            body = _read_tex(m.group(2))
            if not body:
                return m.group(0)
            return f"\n% --- expanded {m.group(1)}{{{m.group(2)}}} ---\n" + body + "\n% --- end expanded ---\n"

        # Apply repeatedly to catch nested includes
        out = text
        for _ in range(3):
            new = pattern.sub(_replace, out)
            if new == out:
                break
            out = new
        return out
    
    def _remove_comments(self, text: str) -> str:
        """Remove LaTeX comments"""
        # Remove % comments (but not \%)
        lines = []
        for line in text.split('\n'):
            # Find first % not preceded by backslash
            pos = 0
            while pos < len(line):
                if line[pos] == '%' and (pos == 0 or line[pos-1] != '\\'):
                    line = line[:pos]
                    break
                pos += 1
            lines.append(line)
        return '\n'.join(lines)
    
    def _extract_title(self, text: str) -> str:
        """Extract paper title"""
        match = re.search(r'\\title\{([^}]+)\}', text)
        if match:
            return self.cleaner.clean(match.group(1))
        return ""
    
    def _extract_abstract(self, text: str) -> str:
        """Extract abstract text"""
        match = re.search(
            r'\\begin\{abstract\}(.*?)\\end\{abstract\}',
            text,
            re.DOTALL
        )
        if match:
            return self.cleaner.clean(match.group(1))
        return ""
    
    def _extract_sections(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract all sections with hierarchy
        
        Returns:
            [{'title': str, 'content': str, 'level': int (1=section, 2=subsection), 'position': int}]
        """
        sections = []
        
        # Find all section markers
        matches = list(self.section_pattern.finditer(text))
        
        for i, match in enumerate(matches):
            section_type = match.group(1)
            title = self.cleaner.clean(match.group(2))
            
            # Determine level
            level_map = {
                'section': 1,
                'subsection': 2,
                'subsubsection': 3
            }
            level = level_map.get(section_type, 1)
            
            # Extract content (text between this section and the next)
            start_pos = match.end()
            if i < len(matches) - 1:
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(text)
            
            content = text[start_pos:end_pos]
            content_clean = self.cleaner.clean(content)
            
            sections.append({
                'title': title,
                'content': content_clean,
                'level': level,
                'position': i
            })
        
        return sections
    
    def _extract_equations(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract all equations with labels and context
        
        Returns:
            [{'latex': str, 'label': str, 'context': str, 'environment': str}]
        """
        equations = []
        
        for match in self.equation_pattern.finditer(text):
            env = match.group(1)  # equation, align, etc.
            latex_content = match.group(2).strip()
            
            # Extract label if present
            label_match = self.label_pattern.search(latex_content)
            label = label_match.group(1) if label_match else ""
            
            # Remove label from latex content
            if label:
                latex_content = self.label_pattern.sub('', latex_content).strip()
            
            # Extract surrounding context (50 chars before and after)
            start_pos = max(0, match.start() - 100)
            end_pos = min(len(text), match.end() + 100)
            context = self.cleaner.clean(text[start_pos:end_pos])
            
            equations.append({
                'latex': latex_content,
                'label': label,
                'context': context,
                'environment': env
            })
        
        return equations
    
    def _extract_tables(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract all tables with captions and rows
        
        Returns:
            [{'caption': str, 'label': str, 'rows': List[List[str]], 'raw_latex': str}]
        """
        tables = []
        
        for table_match in self.table_pattern.finditer(text):
            table_content = table_match.group(1)
            
            # Extract caption using balanced brace matching
            caption = self._extract_balanced_braces(table_content, r'\\caption')
            if caption:
                caption = self._clean_caption(caption)
            
            # Extract label
            label_match = self.label_pattern.search(table_content)
            label = label_match.group(1) if label_match else ""
            
            # Extract tabular content
            tabular_match = self.tabular_pattern.search(table_content)
            if tabular_match:
                tabular_content = tabular_match.group(1)
                rows = self._parse_tabular(tabular_content)
            else:
                rows = []
            
            tables.append({
                'caption': caption,
                'label': label,
                'rows': rows,
                'raw_latex': table_content
            })
        
        return tables
    
    def _parse_tabular(self, tabular_content: str) -> List[List[str]]:
        r"""
        Parse tabular environment into rows and columns
        
        Args:
            tabular_content: Content inside \begin{tabular}...\end{tabular}
        
        Returns:
            List of rows, each row is a list of cell contents
        """
        rows = []
        
        # Remove alignment specifiers and extract table rows
        lines = tabular_content.split('\\\\')
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith('\\hline') or line.startswith('\\toprule'):
                continue
            
            # Split by & (column separator)
            cells = [self.cleaner.clean(cell.strip()) for cell in line.split('&')]
            
            if cells:
                rows.append(cells)
        
        return rows
    
    def _extract_figures(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract all figures with captions and graphics paths
        
        Returns:
            [{'caption': str, 'label': str, 'graphics_path': str, 'raw_latex': str}]
        """
        figures = []
        
        for figure_match in self.figure_pattern.finditer(text):
            figure_content = figure_match.group(1)
            
            # Extract caption using balanced brace matching
            caption = self._extract_balanced_braces(figure_content, r'\\caption')
            if caption:
                caption = self._clean_caption(caption)
            
            # Extract label
            label_match = self.label_pattern.search(figure_content)
            label = label_match.group(1) if label_match else ""
            
            # Extract graphics path
            graphics_match = re.search(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', figure_content)
            graphics_path = graphics_match.group(1) if graphics_match else ""
            
            figures.append({
                'caption': caption,
                'label': label,
                'graphics_path': graphics_path,
                'raw_latex': figure_content
            })
        
        return figures
    
    def _extract_balanced_braces(self, text: str, command: str) -> str:
        """
        Extract content from LaTeX command with nested braces
        E.g., \\caption{text with {nested} braces}
        
        Args:
            text: Text to search in
            command: LaTeX command (e.g., '\\caption')
        
        Returns:
            Content inside braces (without outer braces)
        """
        pattern = re.compile(command + r'\s*\{')
        match = pattern.search(text)
        if not match:
            return ""
        
        start = match.end()  # Position after opening {
        depth = 1
        i = start
        
        while i < len(text) and depth > 0:
            if text[i] == '{' and (i == 0 or text[i-1] != '\\'):
                depth += 1
            elif text[i] == '}' and (i == 0 or text[i-1] != '\\'):
                depth -= 1
            i += 1
        
        if depth == 0:
            return text[start:i-1]  # Exclude closing }
        return ""
    
    def _clean_caption(self, caption: str) -> str:
        """
        Clean caption text while preserving physics content
        Removes \\label but keeps math and formatting
        """
        # Remove \label commands
        caption = re.sub(r'\\label\{[^}]+\}', '', caption)
        
        # Use cleaner but don't truncate
        cleaned = self.cleaner.clean(caption)
        
        return cleaned.strip()
    
    def _extract_cross_references(self, text: str) -> List[Dict[str, str]]:
        r"""
        Extract all cross-references (\ref, \eqref, \cite)
        
        Returns:
            [{'type': 'ref'|'eqref'|'cite', 'target': str, 'context': str}]
        """
        references = []
        
        for match in self.ref_pattern.finditer(text):
            ref_type = match.group(1)
            target = match.group(2)
            
            # Extract context
            start_pos = max(0, match.start() - 100)
            end_pos = min(len(text), match.end() + 100)
            context = self.cleaner.clean(text[start_pos:end_pos])
            
            references.append({
                'type': ref_type,
                'target': target,
                'context': context
            })
        
        return references
