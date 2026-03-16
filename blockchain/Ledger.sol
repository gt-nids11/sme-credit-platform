// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title SMELoanLedger
 * @dev Mocks the blockchain ledger logic using Hyperledger Fabric or Ethereum paradigms.
 */
contract SMELoanLedger {
    
    struct LoanRecord {
        string businessId;
        uint256 creditScore;
        string riskTier;
        string eligibilityStatus;
        uint256 timestamp;
        bool exists;
    }

    // Mapping business IDs to their credit assessment records
    mapping(string => LoanRecord) public ledgerRecords;

    event LoanAssessmentRecorded(string indexed businessId, uint256 creditScore, string eligibilityStatus, uint256 timestamp);

    /**
     * @dev Step 5 - Store SME Credit Assessment Output on Immutable Ledger
     */
    function recordAssessment(string memory _businessId, uint256 _creditScore, string memory _riskTier, string memory _eligibilityStatus) public {
        require(!ledgerRecords[_businessId].exists, "Record already exists for given business ID");

        ledgerRecords[_businessId] = LoanRecord({
            businessId: _businessId,
            creditScore: _creditScore,
            riskTier: _riskTier,
            eligibilityStatus: _eligibilityStatus,
            timestamp: block.timestamp,
            exists: true
        });

        emit LoanAssessmentRecorded(_businessId, _creditScore, _eligibilityStatus, block.timestamp);
    }

    /**
     * @dev Retrieves a recorded assessment from the blockchain
     */
    function getAssessment(string memory _businessId) public view returns (uint256, string memory, string memory, uint256) {
        require(ledgerRecords[_businessId].exists, "No assessment found");
        LoanRecord memory record = ledgerRecords[_businessId];
        return (record.creditScore, record.riskTier, record.eligibilityStatus, record.timestamp);
    }
}
