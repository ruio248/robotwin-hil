"""Use the historical per-decision evaluator with the prelocked geometric-risk critic."""
from settings import EGR_SHA, checkpoint_state
import evaluate

def load_egr(historical_path):
    ck=checkpoint_state(historical_path)
    model=evaluate.Q(ck['normalization']).cuda().eval()
    model.load_state_dict(ck['model'])
    return model,EGR_SHA

if __name__=='__main__':
    evaluate.main(model_loader=load_egr)
