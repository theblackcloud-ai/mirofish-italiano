"""
Servizio di elaborazione del testo
"""

from typing import List, Optional
from ..utils.file_parser import FileParser, split_text_into_chunks


class TextProcessor:
    """Processore di testo"""
    
    @staticmethod
    def extract_from_files(file_paths: List[str]) -> str:
        """Estrai testo da più file"""
        return FileParser.extract_from_multiple(file_paths)
    
    @staticmethod
    def split_text(
        text: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[str]:
        """
        Suddividi il testo
        
        Args:
            text: testo originale
            chunk_size: dimensione del blocco
            overlap: dimensione della sovrapposizione
            
        Returns:
            elenco di blocchi di testo
        """
        return split_text_into_chunks(text, chunk_size, overlap)
    
    @staticmethod
    def preprocess_text(text: str) -> str:
        """
        Preelabora il testo
        - Rimuovi gli spazi bianchi superflui
        - Normalizza gli a capo
        
        Args:
            text: testo originale
            
        Returns:
            testo elaborato
        """
        import re
        
        # 标准化换行
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # 移除连续空行（保留最多两个换行）
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 移除行首行尾空白
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text.strip()
    
    @staticmethod
    def get_text_stats(text: str) -> dict:
        """Ottieni statistiche del testo"""
        return {
            "total_chars": len(text),
            "total_lines": text.count('\n') + 1,
            "total_words": len(text.split()),
        }

