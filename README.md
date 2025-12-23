

# Matilo Model Serving Worker (mmsw) Template




## Module Integration Guide

- Module Setup

```bash
# pipenv 가 설치되어 있지 않다면 pipenv 설치
$ pip install pipenv

# pipenv 로 python 가상 환경 생성
$ pipenv --python 3.11
Virtualenv location: C:\Users\user\.virtualenvs\model-serving-template-fpjeSIO9
Pipfile.lock not found, creating...

# Matilo Model Serving Worker Python 모듈 설치
$ pipenv install mmsw


# ex. torch 일 경우 GPU 를 사용하기 위해서 다음과 같이 종속 모듈 설치
$ pipenv install torch==2.9.1+cu130 torchaudio==2.9.1+cu130 torchvision==0.24.1+cu130 --index=https://download.pytorch.org/whl/cu130

# ex. tensorflow 일 경우 GPU 를 사용하기 위해서 다음과 같이 종속 모듈 설치
$ pipenv install tensorflow[and-cuda]==2.20.0
```




- Module Integration

```py
import json

import torch
from rdkit import Chem

from mmsw.mmsw import MMSWParams, MMSWResult, ModelStatus


"""
**모델이 실행될 콜백 함수**

MMSWParams class 정의 (모델이 실행될 콜백 함수)

- **params: MMSWParams**: 모델 구동에 필요한 인자 정보
  - **id**: 모델 실행 요청 ID
  - **model_name**: 모델명
  - **model_params**: 모델 실행을 위한 매개 변수 (JSON 문자열 형태)
  - **image_root**: 모델 실행 결과에 이미지가 포함된 경우 이미지를 저장 할 루트 패스
    ex) /var/www/2025/12/ 와 같이 전달된 경우 /var/www/2025/12/m1_1_01.png 형태로 저장
    여기서 m1 은 모델명, 1 은 모델 실행 요청 ID, 01 은 이미지가 여러개 일 경우 순서
  - **image_host**: 모델 실행 결과에 이미지가 포함된 경우 JSON 형태로 결과를 반환시 호스팅 되는 서버의 호스트 정보
    ex) http://192.168.0.1:8080/2025/12/ 와 같이 전달된 경우 http://192.168.0.1:8080/2025/12/m1_1_01.png 형태로 JSON 결과에 포함

    
MMSWResult class 정의 (모델 서빙 결과 반환 정보)

- **status**: 모델의 실행 결과의 상태 (ModelStatus enum 사용)
- **model_result**: 모델 실행 결과가 저장된 변수 (JSON 문자열 형태)


ModelStatus enum 정의 (모델 서빙의 상태 정보)

- READY : 모델 서빙 대기
- RUN : 모델 구동 중
- FAIL : 모델 구동 실패
- BADPARAM : 잘못된 매개변수
- TIMEOUT : 모델 구동 타임아웃
- CANCEL : 모델 구동 취소
- COMPLETE : 모델 구동 완료
"""
def run_model(model_params: MMSWParams) -> MMSWResult:

    # TODO: 1. 모델 매개변수의 유효성 체크 (예시)

    try:
        json_params = json.loads(model_params.model_params)
        gen_size = json_params["gen_size"]
        scaffold = json_params["scaffold"]
        
        mol = Chem.MolFromSmiles(scaffold)
        if not gen_size or gen_size < 0 or gen_size > 100 or not scaffold or not mol:
            # 모델 매개변수가 요효하지 않다면 다음과 같이 매개변수 오류를 반환
            return MMSWResult(status=ModelStatus.BADPARAM, model_result=json.dumps({"result": "Bad Param"}, ensure_ascii=False))
        Chem.SanitizeMol(mol)
    except Exception:
        return MMSWResult(status=ModelStatus.BADPARAM, model_result=json.dumps({"result": "Bad Model Param - JSON Format"}, ensure_ascii=False))
    

    # TODO: 2. 모델 실행 코드 연동

    device = None
    model = None
    checkpoint = None

    try:
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
        else:
            device = torch.device('cpu')


        # TODO: 모델 실행 중 예외가 발생할 경우를 대비해서 반드시 try ... except 구분을 사용한다
        # 함수를 반환할 때는 반드시 MMSWResult 클래스로 반환한다


        # TODO: 3. 모델의 출력 결과를 JSON 정보를 저장 (예시)
        model_result = [canonic_smiles(s) for s in results['smiles']]
        print("✓ 생성된 분자 리스트 \n",model_result )

    except Exception as e:
        return MMSWResult(status=ModelStatus.FAIL, model_result=json.dumps({"result": str(e)}, ensure_ascii=False))
    finally:
        if model:
            model.cpu()
            del model
        if checkpoint:
            del checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()  # 모든 CUDA 작업 완료 대기

    
    # TODO: 4. 모델 실행 결과의 상태와 출력 정보를 JSON 문자열로 전달
    return MMSWResult(status=ModelStatus.COMPLETE, model_result=json.dumps({"result": model_result}, ensure_ascii=False))


if __name__ == '__main__':

    # 모델에 입력될 정보 예시
    model_input_json = {
        "gen_size": 10,
        "scaffold": "O=C(Cc1ccccc1)"
    }
    model_input_params = MMSWParams(
        id=1,                       # 임의의 값
        model_name='m0',            # 임의의 값
        model_params=json.dumps(model_input_json, ensure_ascii=False),  # 모델 입력 json 문자열
        image_root="C:\\Dev\\image_root\\",     # 모델 출력이 이미지 일 경우 루트 경로
        image_host="http://localhost/"          # 모델 출력이 이미지 일 경우 호스트 경로
        )
    mmsw_result: MMSWResult = run_model(model_params=model_input_params)
    print(mmsw_result)
```



