from sklearn.metrics import confusion_matrix

def calculate_business_cost(y_true, y_pred, fp_cost=50, fn_cost=500):
    """
    Calculates the total business cost based on the confusion matrix.
    
    Arguments:
    y_true -- Actual values (0 or 1)
    y_pred -- Predicted values (0 or 1)
    fp_cost -- Cost of a False Positive (Retention cost, e.g., $50 discount)
    fn_cost -- Cost of a False Negative (Lost Customer value, e.g., $500 LTV)
    
    Returns:
    total_cost -- The calculated financial loss
    cm -- The confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    total_cost = (fp * fp_cost) + (fn * fn_cost)
    
    return total_cost, cm