"""
LSTM-based model architectures for time series forecasting.
"""
import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, List


class LSTMTransportModel(nn.Module):
    """LSTM-based model for transportation time series forecasting.
    
    This model uses an LSTM to process sequential transportation data and make
    predictions about future states.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """Initialize the LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in each LSTM layer
            num_layers: Number of LSTM layers
            output_size: Number of output features
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            device: Device to run the model on
        """
        super().__init__()
        self.device = device
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output layer
        self.fc = nn.Linear(
            hidden_size * (2 if bidirectional else 1),
            output_size
        )
        
        # Initialize hidden and cell states
        self.hidden = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden state if not already done
        if self.hidden is None or self.hidden[0].size(1) != x.size(0):
            self._init_hidden(x.size(0))
        
        # LSTM forward pass
        lstm_out, self.hidden = self.lstm(x, self.hidden)
        
        # Only take the output from the final time step
        if self.bidirectional:
            # For bidirectional, concat the forward and backward final states
            out = torch.cat((lstm_out[:, -1, :self.hidden_size], 
                            lstm_out[:, 0, self.hidden_size:]), dim=1)
        else:
            # For unidirectional, just take the final output
            out = lstm_out[:, -1, :]
        
        # Pass through the fully connected layer
        out = self.fc(out)
        
        return out
    
    def _init_hidden(self, batch_size: int) -> None:
        """Initialize hidden and cell states.
        
        Args:
            batch_size: Batch size
        """
        # Initialize hidden state with zeros
        num_directions = 2 if self.bidirectional else 1
        
        self.hidden = (
            torch.zeros(
                self.num_layers * num_directions,
                batch_size,
                self.hidden_size
            ).to(self.device),
            torch.zeros(
                self.num_layers * num_directions,
                batch_size,
                self.hidden_size
            ).to(self.device)
        )
    
    def reset_hidden(self) -> None:
        """Reset the hidden state."""
        self.hidden = None


class MultiOutputLSTM(nn.Module):
    """LSTM model with multiple output heads for different prediction tasks.
    
    This model can predict multiple targets simultaneously, which is useful for
    predicting different aspects of transportation (e.g., speed, delay, mode).
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_sizes: List[int] = None,
        dropout: float = 0.2,
        bidirectional: bool = False,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """Initialize the multi-output LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in each LSTM layer
            num_layers: Number of LSTM layers
            output_sizes: List of output sizes for each prediction head
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            device: Device to run the model on
        """
        super().__init__()
        
        if output_sizes is None:
            output_sizes = [1]  # Default to single output
            
        self.device = device
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_outputs = len(output_sizes)
        
        # Shared LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Multiple output heads
        num_directions = 2 if bidirectional else 1
        for i, size in enumerate(output_sizes):
            setattr(
                self,
                f"head_{i}",
                nn.Linear(hidden_size * num_directions, size)
            )
        
        # Initialize hidden and cell states
        self.hidden = None
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Tuple of output tensors, one for each prediction head
        """
        # Initialize hidden state if not already done
        if self.hidden is None or self.hidden[0].size(1) != x.size(0):
            self._init_hidden(x.size(0))
        
        # LSTM forward pass
        lstm_out, self.hidden = self.lstm(x, self.hidden)
        
        # Get the final time step output
        if self.bidirectional:
            # For bidirectional, concat the forward and backward final states
            out = torch.cat((lstm_out[:, -1, :self.hidden_size], 
                            lstm_out[:, 0, self.hidden_size:]), dim=1)
        else:
            # For unidirectional, just take the final output
            out = lstm_out[:, -1, :]
        
        # Pass through each output head
        outputs = []
        for i in range(self.num_outputs):
            head = getattr(self, f"head_{i}")
            outputs.append(head(out))
        
        return tuple(outputs)
    
    def _init_hidden(self, batch_size: int) -> None:
        """Initialize hidden and cell states.
        
        Args:
            batch_size: Batch size
        """
        # Initialize hidden state with zeros
        num_directions = 2 if self.bidirectional else 1
        
        self.hidden = (
            torch.zeros(
                self.num_layers * num_directions,
                batch_size,
                self.hidden_size
            ).to(self.device),
            torch.zeros(
                self.num_layers * num_directions,
                batch_size,
                self.hidden_size
            ).to(self.device)
        )
    
    def reset_hidden(self) -> None:
        """Reset the hidden state."""
        self.hidden = None
