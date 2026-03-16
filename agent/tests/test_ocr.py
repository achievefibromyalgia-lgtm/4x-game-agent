"""Unit tests for OCR Engine."""
import os
import pytest
from unittest.mock import Mock, patch, MagicMock


class TestOCREngine:
    """Test cases for OCREngine class."""

    @patch("agent.ocr.PaddleOCR")
    def test_init_default_lang(self, mock_paddle):
        """Test OCR engine initialization with default English language."""
        from agent.ocr import OCREngine
        ocr = OCREngine()
        mock_paddle.assert_called_once_with(lang="en")

    @patch("agent.ocr.PaddleOCR")
    def test_init_custom_lang(self, mock_paddle):
        """Test OCR engine initialization with custom language."""
        from agent.ocr import OCREngine
        ocr = OCREngine(lang="ch")
        mock_paddle.assert_called_once_with(lang="ch")

    @patch("agent.ocr.PaddleOCR")
    @patch("os.path.getmtime")
    @patch("os.path.exists", return_value=True)
    def test_read_all_caches_result(self, mock_exists, mock_mtime, mock_paddle):
        """Test that read_all returns cached results for same file."""
        from agent.ocr import OCREngine
        
        mock_mtime.return_value = 12345
        mock_ocr_instance = Mock()
        mock_ocr_instance.predict.return_value = [
            {"rec_texts": ["Test"], "rec_scores": [0.9], "dt_polys": [[[10, 10], [50, 10], [50, 30], [10, 30]]]}
        ]
        mock_paddle.return_value = mock_ocr_instance

        ocr = OCREngine()
        
        # First call
        result1 = ocr.read_all("/tmp/test.png")
        
        # Second call with same file should use cache
        result2 = ocr.read_all("/tmp/test.png")
        
        assert result1 == result2
        assert mock_ocr_instance.predict.call_count == 1

    @patch("agent.ocr.PaddleOCR")
    @patch("os.path.getmtime")
    @patch("os.path.exists", return_value=True)
    def test_read_all_returns_text_results(self, mock_exists, mock_mtime, mock_paddle):
        """Test that read_all returns properly formatted text results."""
        from agent.ocr import OCREngine
        
        mock_mtime.return_value = 12345
        mock_ocr_instance = Mock()
        mock_ocr_instance.predict.return_value = [
            {"rec_texts": ["Hello", "World"], "rec_scores": [0.9, 0.85], "dt_polys": [[[10, 10], [50, 10], [50, 30], [10, 30]], [[60, 10], [100, 10], [100, 30], [60, 30]]]}
        ]
        mock_paddle.return_value = mock_ocr_instance

        ocr = OCREngine()
        result = ocr.read_all("/tmp/test.png")
        
        assert len(result) == 2
        assert result[0]["text"] == "Hello"
        assert result[0]["confidence"] == 0.9
        assert result[1]["text"] == "World"
        assert result[1]["confidence"] == 0.85

    @patch("agent.ocr.PaddleOCR")
    @patch("os.path.getmtime")
    @patch("os.path.exists", return_value=True)
    def test_read_all_filters_low_confidence(self, mock_exists, mock_mtime, mock_paddle):
        """Test that read_all filters out low confidence results."""
        from agent.ocr import OCREngine
        
        mock_mtime.return_value = 12345
        mock_ocr_instance = Mock()
        # Include one low confidence result (below 0.5 threshold)
        mock_ocr_instance.predict.return_value = [
            {"rec_texts": ["High", "Low"], "rec_scores": [0.9, 0.3], "dt_polys": [[[10, 10], [50, 10], [50, 30], [10, 30]], [[60, 10], [100, 10], [100, 30], [60, 30]]]}
        ]
        mock_paddle.return_value = mock_ocr_instance

        ocr = OCREngine()
        result = ocr.read_all("/tmp/test.png")
        
        assert len(result) == 1
        assert result[0]["text"] == "High"

    @patch("agent.ocr.PaddleOCR")
    @patch("os.path.getmtime")
    @patch("os.path.exists", return_value=True)
    def test_read_all_filters_empty_text(self, mock_exists, mock_mtime, mock_paddle):
        """Test that read_all filters out empty text results."""
        from agent.ocr import OCREngine
        
        mock_mtime.return_value = 12345
        mock_ocr_instance = Mock()
        mock_ocr_instance.predict.return_value = [
            {"rec_texts": ["Valid", "", "  "], "rec_scores": [0.9, 0.9, 0.9], "dt_polys": [[[10, 10], [50, 10], [50, 30], [10, 30]], [[60, 10], [100, 10], [100, 30], [60, 30]], [[110, 10], [150, 10], [150, 30], [110, 30]]]}
        ]
        mock_paddle.return_value = mock_ocr_instance

        ocr = OCREngine()
        result = ocr.read_all("/tmp/test.png")
        
        assert len(result) == 1
        assert result[0]["text"] == "Valid"

    @patch("agent.ocr.PaddleOCR")
    @patch("agent.ocr.Image.open")
    def test_read_region_crop_and_adjust_coordinates(self, mock_image_open, mock_paddle):
        """Test that read_region crops image and adjusts coordinates."""
        from agent.ocr import OCREngine
        
        # Mock PIL Image
        mock_img = MagicMock()
        mock_cropped = MagicMock()
        mock_image_open.return_value = mock_img
        mock_img.crop.return_value = mock_cropped
        
        # Mock OCR results
        mock_ocr_instance = Mock()
        mock_ocr_instance.predict.return_value = [
            {"rec_texts": ["Cropped"], "rec_scores": [0.9], "dt_polys": [[[5, 5], [20, 5], [20, 15], [5, 15]]]}
        ]
        mock_paddle.return_value = mock_ocr_instance

        ocr = OCREngine()
        result = ocr.read_region("/tmp/test.png", (100, 200, 300, 400))
        
        # Check crop was called with correct coordinates
        mock_img.crop.assert_called_once_with(100, 200, 300, 400)
        
        # Check coordinates were adjusted
        assert result[0]["x"] == 105  # 5 + 100
        assert result[0]["y"] == 205  # 5 + 200

    @patch("agent.ocr.PaddleOCR")
    @patch("os.path.getmtime", side_effect=OSError("File not found"))
    def test_read_all_handles_missing_file(self, mock_mtime, mock_paddle):
        """Test that read_all handles missing files gracefully."""
        from agent.ocr import OCREngine
        
        mock_ocr_instance = Mock()
        mock_ocr_instance.predict.return_value = []
        mock_paddle.return_value = mock_ocr_instance

        ocr = OCREngine()
        result = ocr.read_all("/nonexistent/file.png")
        
        assert result == []
