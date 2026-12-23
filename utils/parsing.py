from argparse import ArgumentParser,FileType
def parse_train_args():
    # General arguments
    parser = ArgumentParser()
    # parser.add_argument('--config', type=FileType(mode='r'), default=None)
    parser.add_argument('--data_set', type=str, default='PNA_keys.csv', help='Path to training set file')
    parser.add_argument('--save_dir', type=str, default='workdir', help='Folder in which to save model and logs')
    parser.add_argument('--local_rank', type=int, default = -1,help='local rank for DistributedDataParallel')
    parser.add_argument('--save_model', type=str, default = 'workdir/M2-PRNet/2025-10-09-22-33-13/save_best_model_0.pt',help='model for test or restart training')
    parser.add_argument('--lmdb_cache', type=str, default='lmdbs/DGL2rdock', help='Folder containing trainging data in lmdb format')
    parser.add_argument('--debug', action='store_true', default=False, help='debug mode for InfoAttention')
    parser.add_argument('--hot_start', action='store_true', default=False, help='Continue training on the basis of the original please set save_model to continue training')
    # Dataset
    parser.add_argument('--train_keys', type=str, default='trainData.pkl', help='Path of file defining the split')
    parser.add_argument('--val_keys', type=str, default='trainData.pkl', help='Path of file defining the split')
    parser.add_argument('--test_keys', type=str, default='testData.pkl', help='Path of file defining the split')
    parser.add_argument('--train_val_mode', type=str, default='uniport_cluster', help='data split mode')
    # parser.add_argument('--test_keys', type=str, default='./data/test_keys', help='Path of file defining the split')
    # distributed training
    parser.add_argument('--ngpu', type=int, default=1, help='Number of gpu for training')
    parser.add_argument('--MASTER_ADDR', type=str, default='localhost', help='localhost or ip address')
    parser.add_argument('--MASTER_PORT', type=str, default='29505', help='port number')
    # Training arguments
    parser.add_argument('--epoch', type=int, default=8
                        , help='Number of epochs for training')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--loss_fn', type=str, default='mse_loss',\
                        choices=['bce_loss','focal_loss','cross_entry','mse_loss','poly_loss_ce','poly_loss_fl'], help='loss function')
    parser.add_argument('--mse_weight', type=float, default=0.8, help='MSE loss weight')
    parser.add_argument('--con_weight', type=float, default=0.2, help='Contrastive loss weight')
    parser.add_argument('--pcc_weight', type=int, default=0.00, help='pcc_weight')
    parser.add_argument('--spcc_weight', type=int, default=0.00, help='spcc_weight')
    parser.add_argument('--gan_weight', type=int, default=0.2, help='gan_weight')
    
    parser.add_argument('--grad_sum', type=int, default=1, help='Number of grad accumulation steps')
    parser.add_argument('--label_smothing', type=float, default=0.0, help='label smothing coefficient')
    parser.add_argument('--eps', type=float, default=4.0, help='focal loss eps')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size on each gpu')
    parser.add_argument('--sampler', action='store_true', default=False, help='dynamic sampler or not')
    parser.add_argument('--scheduler', type=str, default=None, help='LR scheduler')
    parser.add_argument('--patience', type=int, default=20, help='Stop after this many consecutive validations without improvement')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate')
    parser.add_argument('--lr_decay', action='store_true', default=True, help='lr_decay or not')
    parser.add_argument('--max_lr', type=float, default=1e-4, help='max learning rate') 
    parser.add_argument('--pct_start', type=float, default=0.1, help='OneCycleLR parameter')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of workers for preprocessing')
    # Model
    parser.add_argument('--model', type=str, default='M2-PRNet', help='M2-PRNet (alias: InfoAttention), IPA or GVP')
    parser.add_argument('--pred_mode', type=str, default='ligand', help='prediction mode')
    parser.add_argument('--n_graph_layer', type=int, default=2, help='Number of InfoAttention layers')
    parser.add_argument('--threshold', type=float, default=8, help='Radius cutoff for geometric diatance based graph')
    parser.add_argument('--n_FC_layer', type=int, default=3, help='Number of linear layers')
    parser.add_argument('--d_FC_layer', type=int, default=128, help='dims of linear layers')
    parser.add_argument('--n_in_feature', type=int, default=128, help='dims of input features in InfoAttention')
    parser.add_argument('--n_out_feature', type=int, default=128, help='dims of output features in InfoAttention')
    parser.add_argument('--ffn_size', type=int, default=256, help='dims of FFN layers in InfoAttention')
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='Dropout rate for M2-PRNet')
    parser.add_argument('--attention_dropout_rate', type=float, default=0.2, help='Attention dropout rate')
    parser.add_argument('--head_size', type=int, default=4, help='number of attention heads in InfoAttention')
    parser.add_argument('--pos_enc_dim', type=int, default=16, help='position encoding dims')
    parser.add_argument('--edge_dim', type=int, default=64, help='edge feature dims')
    parser.add_argument('--layer_norm', action='store_true', default=True, help='layer norm or not')
    parser.add_argument('--graph_norm', action='store_true', default=True, help='graph norm on node features or not')
    parser.add_argument('--residual', action='store_true', default=True, help='residual connect or not')
    parser.add_argument('--edge_bias', action='store_true', default=True, help='covalent bond informations')
    parser.add_argument('--rel_3d_pos_bias', action='store_true', default=True, help='3d distance informations')
    parser.add_argument('--in_degree_bias', action='store_true', default=True, help='in degree infomations')
    parser.add_argument('--virtual_aromatic_atom', action='store_true', default=True, help='add virtual aromatic atom')
    parser.add_argument('--fingerprintEdge', action='store_true', default=True, help='construct edge based fingerprint information by ProLIF ')
    parser.add_argument('--FP', action='store_true', default=True, help='use AttentiveFP feature or graphformer feature')
    parser.add_argument('--rel_pos_bias', action='store_true', default=True, help=' shortest path distance informations')
    parser.add_argument('--equi', action='store_true', default=False, help='add equi info')
    parser.add_argument('--lap_pos_enc', action='store_true', default=False, help='laplace position infomations')
    parser.add_argument('--ligandonly', action='store_true', default=False, help='only ligand infomations')
    parser.add_argument('--crossatt', action='store_true', default=False, help='cross infomations')
    parser.add_argument('--use_gan', action='store_true', default=False, help='use_gan')
    parser.add_argument('--onlytest', action='store_true', default=False, help='use_gan')
    parser.add_argument('--draw', action='store_true', default=False, help='use_gan')
    parser.add_argument('--contrastive', action='store_true', default=False, help='use_contrastive')
    parser.add_argument('--test_step', type=int, default=100, help='Validate every N optimizer updates')
    parser.add_argument('--useMultiModel', action='store_true', default=False, help='useMultiModel')
    parser.add_argument('--image_network', action='store_true', default=False, help='use image_network')
    parser.add_argument('--share_weights', action='store_true', default=False, help='use share_weights')
    parser.add_argument('--noatom_feat', action='store_true', default=False, help='noatom_feat')
    parser.add_argument('--nores_feat', action='store_true', default=False, help='nores_feat')
    parser.add_argument('--out_cam_dir', type=str, default="visiable5", help='output directory for CAM results')
    parser.add_argument('--image_dir', type=str, default='./data/mydata/nobond_pymol_views', help='Folder containing images for protein and rna residues')
    parser.add_argument('--image_frozen', action='store_true', default=False, help='freeze image network weights or not')
    parser.add_argument('--attn_dump_dir', type=str, default='./attn', help='Folder to dump attention weights for debugging')
    parser.add_argument('--dump_attn', action='store_true', default=False, help='Whether to write attention weights to disk for debugging')

    # Benchmark test and Screen compounds for a target protein
    parser.add_argument('--test', action='store_true', default=False, help='test mode for banchmark test or screen compounds')
    parser.add_argument('--test_mode', type = str,default='one_pose', choices=['one_pose','multi_pose'],help="if dcoking result one pose for a ligand set 'one_pose' or multi poses for a ligand set multi_pose")
    parser.add_argument('--test_flag', type = str,default='external_test',help="anything can help you to identify the test result")
    parser.add_argument('--idx_style', action='store_true', default=False, help='for multi_pose mode to select multi pose test or one pose test in the pose number')
    parser.add_argument('--pose_num', type=int, default=1, \
                        help='select the pose number for multi_pose mode test ,for example : \
                            if pose_num = 3, idx_style=true, just the 3rd pose for test,\
                            but if idx_style=false, the first 3 poses will be test')
    parser.add_argument('--test_path', type=str, default="./data/sample_data/", \
                        help='test directory which contains the banchmark test data dirs')
    parser.add_argument('--test_name', type=str, default="tmp_pockets", \
                        help='test dataset directory which contains the test pockets')
    parser.add_argument('--EF_rates', type=list, default=[0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5], \
                        help='EF rates for banchmark test')
    parser.add_argument('--pred_save_path', type=str, default="./data/test_results/InfoAttention_pred_for_tmp_pockets.csv", \
                        help='path for prediction results in Screening script')
    args = parser.parse_args()
    # Keep the existing run directory and model dispatch for the new alias.
    if args.model.lower() == 'infoattention':
        args.model = 'M2-PRNet'
    if min(args.epoch, args.test_step, args.patience, args.grad_sum) < 1:
        parser.error('--epoch, --test_step, --patience and --grad_sum must be positive')
    return args
