import numpy as np
from sklearn.metrics import precision_score, recall_score, average_precision_score

def findMetrics(yTrue, yPred):
    
    # precision overall
    positive_predictions = np.count_nonzero(yPred) # denominator
    true_positives       = np.sum( np.logical_and(yTrue == 1, yPred == 1) ) # numerator

    if positive_predictions == 0:
        precision = 0
    else:
        precision = true_positives / positive_predictions


    # recall overall
    relevant_positives = np.count_nonzero(yTrue) # denominator

    recall = true_positives / relevant_positives


    # F Measure overall
    numerator   = precision * recall
    denominator = precision + recall

    if denominator == 0:
        f_measure = 0
    else:
        f_measure = (2 * numerator) / denominator


    # classic accuracy overall
    dimensions = yTrue.shape

    accuracy1 = ( np.sum(yTrue == yPred) ) / ( dimensions[0] * dimensions[1] )


    # multi_label accuracy overall
    accuracy2 = true_positives / ( np.sum( np.logical_or(yTrue == 1, yPred == 1) ) )


    # precision per row/column
    positive_predictions_row = np.count_nonzero(yPred, axis=1) # denominators
    positive_predictions_col = np.count_nonzero(yPred, axis=0) # denominators

    true_positives_row       = np.sum( np.logical_and(yTrue == 1, yPred == 1), axis=1 ) # numerators
    true_positives_col       = np.sum( np.logical_and(yTrue == 1, yPred == 1), axis=0 ) # numerators

    positive_predictions_row = positive_predictions_row.astype('float')
    positive_predictions_col = positive_predictions_col.astype('float')

    true_positives_row       = true_positives_row.astype('float')
    true_positives_col       = true_positives_col.astype('float')

    precision_per_row        = np.true_divide( true_positives_row, positive_predictions_row, out=np.zeros_like(true_positives_row), where=positive_predictions_row!=0 )
    precision_per_col        = np.true_divide( true_positives_col, positive_predictions_col, out=np.zeros_like(true_positives_col), where=positive_predictions_col!=0 )

    avrg_precision_row       = np.mean(precision_per_row)
    avrg_precision_col       = np.mean(precision_per_col)


    # recall per row/column
    relevant_positives_row   = np.count_nonzero(yTrue, axis=1) # denominators
    relevant_positives_col   = np.count_nonzero(yTrue, axis=0) # denominators

    relevant_positives_row   = relevant_positives_row.astype('float')
    relevant_positives_col   = relevant_positives_col.astype('float')

    recall_per_row           = np.true_divide( true_positives_row, relevant_positives_row, out=np.zeros_like(true_positives_row), where=relevant_positives_row!=0 )
    recall_per_col           = np.true_divide( true_positives_col, relevant_positives_col, out=np.zeros_like(true_positives_col), where=relevant_positives_col!=0 )

    avrg_recall_row          = np.mean(recall_per_row)
    avrg_recall_col          = np.mean(recall_per_col)


    # # F Measure per row/column
    # numerator_row   = avrg_precision_row * avrg_recall_row
    # denominator_row = avrg_precision_row + avrg_recall_row

    # if denominator_row == 0:
    #     f_measure_row = 0
    # else:
    #     f_measure_row = (2 * numerator_row) / denominator_row

    # numerator_col   = avrg_precision_col * avrg_recall_col
    # denominator_col = avrg_precision_col + avrg_recall_col

    # if denominator_col == 0:
    #     f_measure_col = 0
    # else:
    #     f_measure_col = (2 * numerator_col) / denominator_col


    # # classic accuracy per row/column
    # accuracy1_row = ( np.sum(yTrue == yPred, axis=1) ) / dimensions[1]
    # accuracy1_col = ( np.sum(yTrue == yPred, axis=0) ) / dimensions[0]

    # avrg_acc1_row = np.mean(accuracy1_row)
    # avrg_acc1_col = np.mean(accuracy1_col)


    # # multi_label accuracy per row/column
    # acc2_denominator_row = np.sum( np.logical_or(yTrue == 1, yPred == 1), axis=1 )
    # acc2_denominator_col = np.sum( np.logical_or(yTrue == 1, yPred == 1), axis=0 )

    # acc2_denominator_row = acc2_denominator_row.astype('float')
    # acc2_denominator_col = acc2_denominator_col.astype('float')

    # accuracy2_row        = np.true_divide( true_positives_row, acc2_denominator_row, out=np.zeros_like(true_positives_row), where=acc2_denominator_row!=0 )
    # accuracy2_col        = np.true_divide( true_positives_col, acc2_denominator_col, out=np.zeros_like(true_positives_col), where=acc2_denominator_col!=0 )

    # avrg_acc2_row        = np.mean(accuracy2_row)
    # avrg_acc2_col        = np.mean(accuracy2_col)
    
    
    e_f1 = 2*(avrg_precision_row*avrg_recall_row)/(avrg_precision_row+avrg_recall_row)
    e_f2 = 5*(avrg_precision_row*avrg_recall_row)/(4*avrg_precision_row+avrg_recall_row)
    
    l_f1 = 2*(avrg_precision_col*avrg_recall_col)/(avrg_precision_col+avrg_recall_col)
    l_f2 = 5*(avrg_precision_col*avrg_recall_col)/(4*avrg_precision_col+avrg_recall_col)
    
    mean_f1 = (e_f1+l_f1)/2
    
    # as per DA-MAIC
    print('EP, ER, EF1, EF2, LP, LR, LF1, LF2, MF1',
          avrg_precision_row*100, avrg_recall_row*100, e_f1*100, e_f2*100,\
          avrg_precision_col*100, avrg_recall_col*100, l_f1*100, l_f2*100,
          mean_f1*100)
    

def compute_prec_rec(y_true, y_pred):
    # # Example ground truth and predicted labels
    # y_true = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    # y_pred = np.array([[1, 0, 0, 1], [0, 1, 1, 0]])

    # Compute label-wise precision and recall
    label_precision = precision_score(y_true, y_pred, average='micro')
    label_recall = recall_score(y_true, y_pred, average='micro')

    print("Label-wise Precision:", label_precision)
    print("Label-wise Recall:", label_recall)

    # Compute example-wise precision and recall
    example_precision = precision_score(y_true, y_pred, average='samples')
    example_recall = recall_score(y_true, y_pred, average='samples')

    print("Example-wise Precision:", example_precision)
    print("Example-wise Recall:", example_recall)


def compute_map(y_true, y_scores):
    num_classes = y_true.shape[1]
    ap_scores = []
    for i in range(num_classes):
        ap = average_precision_score(y_true[:, i], y_scores[:, i])
        ap_scores.append(ap)
    mean_ap = np.mean(ap_scores)
    return mean_ap