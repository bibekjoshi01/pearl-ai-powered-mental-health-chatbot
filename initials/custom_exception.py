class ErrorWithPDFLoading(Exception):
    """Exception raised for error while loading pdf"""
    
    def __init__(self, message):
        self.message = message
        
    def __str__(self):
        return "Error: {}".format(self.message)
    